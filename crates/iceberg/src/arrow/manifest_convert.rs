// Licensed to the Apache Software Foundation (ASF) under one
// or more contributor license agreements.  See the NOTICE file
// distributed with this work for additional information
// regarding copyright ownership.  The ASF licenses this file
// to you under the Apache License, Version 2.0 (the
// "License"); you may not use this file except in compliance
// with the License.  You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing,
// software distributed under the License is distributed on an
// "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
// KIND, either express or implied.  See the License for the
// specific language governing permissions and limitations
// under the License.

//! Converts rows of the batches that [`read_manifest_entries`] and
//! [`read_manifest_list`] return into manifest structs, for callers that need
//! structs after filtering the batches.
//!
//! [`read_manifest_entries`]: crate::arrow::read_manifest_entries
//! [`read_manifest_list`]: crate::arrow::read_manifest_list

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use arrow_array::cast::AsArray;
use arrow_array::types::{Int32Type, Int64Type};
use arrow_array::{Array, ArrayRef, Int32Array, Int64Array, MapArray, RecordBatch};
use arrow_buffer::{ArrowNativeType, OffsetBuffer};
use arrow_schema::{DataType, Fields, Schema as ArrowSchema};
use serde_bytes::ByteBuf;

use crate::Result;
use crate::arrow::arrow_struct_to_literal;
use crate::error::invalid_data;
use crate::metadata_columns::get_metadata_field;
use crate::spec::{
    DataContentType, DataFile, DataFileFormat, Datum, FieldSummary, Literal, ManifestContentType,
    ManifestEntry, ManifestFile, ManifestStatus, Schema, Struct, StructType,
};

/// Which fields' statistics a conversion keeps.
#[derive(Clone, Copy)]
pub(crate) enum StatsFields<'a> {
    /// Every field's statistics, for callers that write the files back.
    All,
    /// Only these fields' statistics. The bounds of other fields aren't decoded.
    Only(&'a HashSet<i32>),
}

impl StatsFields<'_> {
    fn is_empty(&self) -> bool {
        matches!(self, StatsFields::Only(ids) if ids.is_empty())
    }

    fn contains(&self, field_id: i32) -> bool {
        match self {
            StatsFields::All => true,
            StatsFields::Only(ids) => ids.contains(&field_id),
        }
    }
}

fn index(fields: &Fields, name: &str) -> Result<usize> {
    fields
        .find(name)
        .map(|(index, _)| index)
        .ok_or_else(|| invalid_data!("manifest batch has no {name} column"))
}

fn batch_column<'a>(batch: &'a RecordBatch, name: &str) -> Result<&'a ArrayRef> {
    batch
        .column_by_name(name)
        .ok_or_else(|| invalid_data!("manifest batch has no {name} column"))
}

fn opt_i32(array: &ArrayRef, row: usize) -> Option<i32> {
    let array = array.as_primitive::<Int32Type>();
    array.is_valid(row).then(|| array.value(row))
}

fn opt_i64(array: &ArrayRef, row: usize) -> Option<i64> {
    let array = array.as_primitive::<Int64Type>();
    array.is_valid(row).then(|| array.value(row))
}

fn required<T>(value: Option<T>, name: &str) -> Result<T> {
    value.ok_or_else(|| invalid_data!("manifest field {name} is null"))
}

fn unsigned(value: i64, name: &str) -> Result<u64> {
    u64::try_from(value).map_err(|_| invalid_data!("manifest field {name} is negative: {value}"))
}

/// A `map<int, _>` column, read by offsets so that a row needs no slice.
struct MapColumn<'a> {
    map: &'a MapArray,
    offsets: &'a OffsetBuffer<i32>,
    keys: &'a Int32Array,
    values: &'a ArrayRef,
}

impl<'a> MapColumn<'a> {
    fn try_new(array: &'a ArrayRef, name: &str) -> Result<Self> {
        let map = array
            .as_map_opt()
            .ok_or_else(|| invalid_data!("manifest column {name} is not a map"))?;
        Ok(Self {
            map,
            offsets: map.offsets(),
            keys: map
                .keys()
                .as_primitive_opt::<Int32Type>()
                .ok_or_else(|| invalid_data!("manifest column {name} has non-int keys"))?,
            values: map.values(),
        })
    }

    /// The positions of `row`'s entries in `keys` and `values`, empty for a
    /// null map.
    fn entries(&self, row: usize) -> Range<usize> {
        if self.map.is_null(row) {
            return 0..0;
        }
        // `OffsetBuffer` guarantees non-negative, increasing offsets.
        self.offsets[row].as_usize()..self.offsets[row + 1].as_usize()
    }
}

/// The entries of a `map<int, long>` column in `row`, kept for `fields`.
fn long_map(
    map: &MapColumn,
    row: usize,
    fields: StatsFields,
    name: &str,
) -> Result<HashMap<i32, u64>> {
    if fields.is_empty() {
        return Ok(HashMap::new());
    }
    let values = map.values.as_primitive::<Int64Type>();
    let mut out = HashMap::new();
    for i in map.entries(row) {
        let key = map.keys.value(i);
        if fields.contains(key) {
            out.insert(key, unsigned(values.value(i), name)?);
        }
    }
    Ok(out)
}

/// The bounds in `row` for `fields`, decoded against the field types in
/// `schema`. Bounds of fields the schema doesn't have are skipped, as
/// `Manifest::parse_avro` skips them.
fn bounds(
    map: &MapColumn,
    row: usize,
    schema: &Schema,
    fields: StatsFields,
) -> Result<HashMap<i32, Datum>> {
    if fields.is_empty() {
        return Ok(HashMap::new());
    }
    let values = map.values.as_binary::<i32>();
    let mut out = HashMap::new();
    for i in map.entries(row) {
        let key = map.keys.value(i);
        if !fields.contains(key) {
            continue;
        }
        let Some(field) = schema
            .field_by_id(key)
            .or_else(|| get_metadata_field(key).ok())
        else {
            continue;
        };
        let field_type = field
            .field_type
            .as_primitive_type()
            .ok_or_else(|| invalid_data!("field {} is not a primitive type", field.name))?
            .clone();
        out.insert(key, Datum::try_from_bytes(values.value(i), field_type)?);
    }
    Ok(out)
}

fn long_list(array: &ArrayRef, row: usize) -> Option<Vec<i64>> {
    let list = array.as_list::<i32>();
    list.is_valid(row).then(|| {
        list.value(row)
            .as_primitive::<Int64Type>()
            .values()
            .to_vec()
    })
}

fn int_list(array: &ArrayRef, row: usize) -> Option<Vec<i32>> {
    let list = array.as_list::<i32>();
    list.is_valid(row).then(|| {
        list.value(row)
            .as_primitive::<Int32Type>()
            .values()
            .to_vec()
    })
}

/// Where each column of a manifest entry batch sits, and the type of its
/// partition column. Every batch of one manifest has the same schema, so a
/// cached manifest resolves this once instead of once per batch.
#[derive(Debug)]
pub(crate) struct ManifestEntryLayout {
    columns: usize,
    status: usize,
    snapshot_id: usize,
    sequence_number: usize,
    file_sequence_number: usize,
    data_file: usize,
    content: usize,
    file_path: usize,
    file_format: usize,
    partition: usize,
    record_count: usize,
    file_size_in_bytes: usize,
    column_sizes: usize,
    value_counts: usize,
    null_value_counts: usize,
    nan_value_counts: usize,
    lower_bounds: usize,
    upper_bounds: usize,
    key_metadata: usize,
    split_offsets: usize,
    equality_ids: usize,
    sort_order_id: usize,
    first_row_id: usize,
    referenced_data_file: usize,
    content_offset: usize,
    content_size_in_bytes: usize,
    partition_type: StructType,
}

impl ManifestEntryLayout {
    /// The layout of batches with `schema`, whose partition column has
    /// `partition_type`.
    pub(crate) fn try_new(schema: &ArrowSchema, partition_type: StructType) -> Result<Self> {
        let top = schema.fields();
        let data_file = match top[index(top, "data_file")?].data_type() {
            DataType::Struct(fields) => fields,
            _ => return Err(invalid_data!("manifest column data_file is not a struct")),
        };
        Ok(Self {
            columns: top.len(),
            status: index(top, "status")?,
            snapshot_id: index(top, "snapshot_id")?,
            sequence_number: index(top, "sequence_number")?,
            file_sequence_number: index(top, "file_sequence_number")?,
            data_file: index(top, "data_file")?,
            content: index(data_file, "content")?,
            file_path: index(data_file, "file_path")?,
            file_format: index(data_file, "file_format")?,
            partition: index(data_file, "partition")?,
            record_count: index(data_file, "record_count")?,
            file_size_in_bytes: index(data_file, "file_size_in_bytes")?,
            column_sizes: index(data_file, "column_sizes")?,
            value_counts: index(data_file, "value_counts")?,
            null_value_counts: index(data_file, "null_value_counts")?,
            nan_value_counts: index(data_file, "nan_value_counts")?,
            lower_bounds: index(data_file, "lower_bounds")?,
            upper_bounds: index(data_file, "upper_bounds")?,
            key_metadata: index(data_file, "key_metadata")?,
            split_offsets: index(data_file, "split_offsets")?,
            equality_ids: index(data_file, "equality_ids")?,
            sort_order_id: index(data_file, "sort_order_id")?,
            first_row_id: index(data_file, "first_row_id")?,
            referenced_data_file: index(data_file, "referenced_data_file")?,
            content_offset: index(data_file, "content_offset")?,
            content_size_in_bytes: index(data_file, "content_size_in_bytes")?,
            partition_type,
        })
    }

    /// The type of the partition column, as the manifest was written.
    pub(crate) fn partition_type(&self) -> &StructType {
        &self.partition_type
    }
}

/// The columns of a manifest entry batch, resolved once per batch.
pub(crate) struct ManifestEntryColumns<'a> {
    status: &'a ArrayRef,
    snapshot_id: &'a ArrayRef,
    sequence_number: &'a ArrayRef,
    file_sequence_number: &'a ArrayRef,
    content: &'a ArrayRef,
    file_path: &'a ArrayRef,
    file_format: &'a ArrayRef,
    partitions: Vec<Option<Literal>>,
    record_count: &'a ArrayRef,
    file_size_in_bytes: &'a ArrayRef,
    column_sizes: MapColumn<'a>,
    value_counts: MapColumn<'a>,
    null_value_counts: MapColumn<'a>,
    nan_value_counts: MapColumn<'a>,
    lower_bounds: MapColumn<'a>,
    upper_bounds: MapColumn<'a>,
    key_metadata: &'a ArrayRef,
    split_offsets: &'a ArrayRef,
    equality_ids: &'a ArrayRef,
    sort_order_id: &'a ArrayRef,
    first_row_id: &'a ArrayRef,
    referenced_data_file: &'a ArrayRef,
    content_offset: &'a ArrayRef,
    content_size_in_bytes: &'a ArrayRef,
}

impl<'a> ManifestEntryColumns<'a> {
    /// Resolves the columns of `batch`, whose schema `layout` describes.
    pub(crate) fn try_new(batch: &'a RecordBatch, layout: &ManifestEntryLayout) -> Result<Self> {
        if batch.num_columns() != layout.columns {
            return Err(invalid_data!("manifest batch does not match its layout"));
        }
        let data_file = batch
            .column(layout.data_file)
            .as_struct_opt()
            .ok_or_else(|| invalid_data!("manifest column data_file is not a struct"))?;
        Ok(Self {
            status: batch.column(layout.status),
            snapshot_id: batch.column(layout.snapshot_id),
            sequence_number: batch.column(layout.sequence_number),
            file_sequence_number: batch.column(layout.file_sequence_number),
            content: data_file.column(layout.content),
            file_path: data_file.column(layout.file_path),
            file_format: data_file.column(layout.file_format),
            partitions: arrow_struct_to_literal(
                data_file.column(layout.partition),
                &layout.partition_type,
            )?,
            record_count: data_file.column(layout.record_count),
            file_size_in_bytes: data_file.column(layout.file_size_in_bytes),
            column_sizes: MapColumn::try_new(
                data_file.column(layout.column_sizes),
                "column_sizes",
            )?,
            value_counts: MapColumn::try_new(
                data_file.column(layout.value_counts),
                "value_counts",
            )?,
            null_value_counts: MapColumn::try_new(
                data_file.column(layout.null_value_counts),
                "null_value_counts",
            )?,
            nan_value_counts: MapColumn::try_new(
                data_file.column(layout.nan_value_counts),
                "nan_value_counts",
            )?,
            lower_bounds: MapColumn::try_new(
                data_file.column(layout.lower_bounds),
                "lower_bounds",
            )?,
            upper_bounds: MapColumn::try_new(
                data_file.column(layout.upper_bounds),
                "upper_bounds",
            )?,
            key_metadata: data_file.column(layout.key_metadata),
            split_offsets: data_file.column(layout.split_offsets),
            equality_ids: data_file.column(layout.equality_ids),
            sort_order_id: data_file.column(layout.sort_order_id),
            first_row_id: data_file.column(layout.first_row_id),
            referenced_data_file: data_file.column(layout.referenced_data_file),
            content_offset: data_file.column(layout.content_offset),
            content_size_in_bytes: data_file.column(layout.content_size_in_bytes),
        })
    }

    /// Whether the entry in `row` is live: added or existing.
    pub(crate) fn is_alive(&self, row: usize) -> bool {
        opt_i32(self.status, row) != Some(ManifestStatus::Deleted as i32)
    }

    /// The entry in `row`, keeping the statistics of `fields`. `schema` is the
    /// table schema the manifest was written with, which decodes its bounds.
    pub(crate) fn entry(
        &self,
        row: usize,
        schema: &Schema,
        partition_spec_id: i32,
        fields: StatsFields,
    ) -> Result<ManifestEntry> {
        // A partition type with no fields converts to no values at all.
        let partition = match self.partitions.get(row) {
            Some(Some(Literal::Struct(partition))) => partition.clone(),
            Some(Some(_)) => return Err(invalid_data!("partition value is not a struct")),
            Some(None) | None => Struct::empty(),
        };
        let key_metadata = self.key_metadata.as_binary::<i32>();
        let referenced = self.referenced_data_file.as_string::<i32>();
        let data_file = DataFile {
            content: DataContentType::try_from(required(opt_i32(self.content, row), "content")?)?,
            file_path: self.file_path.as_string::<i32>().value(row).to_string(),
            file_format: self
                .file_format
                .as_string::<i32>()
                .value(row)
                .parse::<DataFileFormat>()?,
            partition,
            record_count: unsigned(
                required(opt_i64(self.record_count, row), "record_count")?,
                "record_count",
            )?,
            file_size_in_bytes: unsigned(
                required(opt_i64(self.file_size_in_bytes, row), "file_size_in_bytes")?,
                "file_size_in_bytes",
            )?,
            column_sizes: long_map(&self.column_sizes, row, fields, "column_sizes")?,
            value_counts: long_map(&self.value_counts, row, fields, "value_counts")?,
            null_value_counts: long_map(&self.null_value_counts, row, fields, "null_value_counts")?,
            nan_value_counts: long_map(&self.nan_value_counts, row, fields, "nan_value_counts")?,
            lower_bounds: bounds(&self.lower_bounds, row, schema, fields)?,
            upper_bounds: bounds(&self.upper_bounds, row, schema, fields)?,
            key_metadata: key_metadata
                .is_valid(row)
                .then(|| key_metadata.value(row).to_vec()),
            split_offsets: long_list(self.split_offsets, row),
            equality_ids: int_list(self.equality_ids, row),
            sort_order_id: opt_i32(self.sort_order_id, row),
            first_row_id: opt_i64(self.first_row_id, row),
            partition_spec_id,
            referenced_data_file: referenced
                .is_valid(row)
                .then(|| referenced.value(row).to_string()),
            content_offset: opt_i64(self.content_offset, row),
            content_size_in_bytes: opt_i64(self.content_size_in_bytes, row),
        };
        Ok(ManifestEntry {
            status: ManifestStatus::try_from(required(opt_i32(self.status, row), "status")?)?,
            snapshot_id: opt_i64(self.snapshot_id, row),
            sequence_number: opt_i64(self.sequence_number, row),
            file_sequence_number: opt_i64(self.file_sequence_number, row),
            data_file,
        })
    }
}

/// The manifest list entries in `batch`, one per row for which `keep` is true.
pub(crate) fn manifest_files(
    batch: &RecordBatch,
    keep: impl Fn(usize) -> bool,
) -> Result<Vec<ManifestFile>> {
    let i32_column = |name: &str| -> Result<&Int32Array> {
        batch_column(batch, name)?
            .as_primitive_opt::<Int32Type>()
            .ok_or_else(|| invalid_data!("manifest list column {name} is not an int"))
    };
    let i64_column = |name: &str| -> Result<&Int64Array> {
        batch_column(batch, name)?
            .as_primitive_opt::<Int64Type>()
            .ok_or_else(|| invalid_data!("manifest list column {name} is not a long"))
    };
    let manifest_path = batch_column(batch, "manifest_path")?.as_string::<i32>();
    let partitions = batch_column(batch, "partitions")?.as_list::<i32>();
    let key_metadata = batch_column(batch, "key_metadata")?.as_binary::<i32>();
    let manifest_length = i64_column("manifest_length")?;
    let partition_spec_id = i32_column("partition_spec_id")?;
    let content = i32_column("content")?;
    let sequence_number = i64_column("sequence_number")?;
    let min_sequence_number = i64_column("min_sequence_number")?;
    let added_snapshot_id = i64_column("added_snapshot_id")?;
    let file_counts = [
        ("added_files_count", i32_column("added_files_count")?),
        ("existing_files_count", i32_column("existing_files_count")?),
        ("deleted_files_count", i32_column("deleted_files_count")?),
    ];
    let row_counts = [
        ("added_rows_count", i64_column("added_rows_count")?),
        ("existing_rows_count", i64_column("existing_rows_count")?),
        ("deleted_rows_count", i64_column("deleted_rows_count")?),
    ];
    let first_row_id = i64_column("first_row_id")?;
    let get_i32 = |array: &Int32Array, row: usize| array.is_valid(row).then(|| array.value(row));
    let get_i64 = |array: &Int64Array, row: usize| array.is_valid(row).then(|| array.value(row));
    let count = |(name, array): (&str, &Int32Array), row: usize| -> Result<Option<u32>> {
        get_i32(array, row)
            .map(|v| u32::try_from(v).map_err(|_| invalid_data!("{name} is negative: {v}")))
            .transpose()
    };
    let rows = |(name, array): (&str, &Int64Array), row: usize| -> Result<Option<u64>> {
        get_i64(array, row).map(|v| unsigned(v, name)).transpose()
    };
    (0..batch.num_rows())
        .filter(|&row| keep(row))
        .map(|row| {
            let summaries = partitions.is_valid(row).then(|| {
                let summaries = partitions.value(row);
                let summaries = summaries.as_struct();
                let contains_null = summaries.column(0).as_boolean();
                let contains_nan = summaries.column(1).as_boolean();
                let lower = summaries.column(2).as_binary::<i32>();
                let upper = summaries.column(3).as_binary::<i32>();
                (0..summaries.len())
                    .map(|i| FieldSummary {
                        contains_null: contains_null.value(i),
                        contains_nan: contains_nan.is_valid(i).then(|| contains_nan.value(i)),
                        lower_bound: lower
                            .is_valid(i)
                            .then(|| ByteBuf::from(lower.value(i).to_vec())),
                        upper_bound: upper
                            .is_valid(i)
                            .then(|| ByteBuf::from(upper.value(i).to_vec())),
                    })
                    .collect()
            });
            Ok(ManifestFile {
                manifest_path: manifest_path.value(row).to_string(),
                manifest_length: required(get_i64(manifest_length, row), "manifest_length")?,
                partition_spec_id: required(get_i32(partition_spec_id, row), "partition_spec_id")?,
                content: ManifestContentType::try_from(required(
                    get_i32(content, row),
                    "content",
                )?)?,
                sequence_number: required(get_i64(sequence_number, row), "sequence_number")?,
                min_sequence_number: required(
                    get_i64(min_sequence_number, row),
                    "min_sequence_number",
                )?,
                added_snapshot_id: required(get_i64(added_snapshot_id, row), "added_snapshot_id")?,
                added_files_count: count(file_counts[0], row)?,
                existing_files_count: count(file_counts[1], row)?,
                deleted_files_count: count(file_counts[2], row)?,
                added_rows_count: rows(row_counts[0], row)?,
                existing_rows_count: rows(row_counts[1], row)?,
                deleted_rows_count: rows(row_counts[2], row)?,
                partitions: summaries,
                key_metadata: key_metadata
                    .is_valid(row)
                    .then(|| key_metadata.value(row).to_vec()),
                first_row_id: get_i64(first_row_id, row)
                    .map(|v| unsigned(v, "first_row_id"))
                    .transpose()?,
            })
        })
        .collect()
}
