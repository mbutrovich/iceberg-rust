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

use arrow_array::cast::AsArray;
use arrow_array::types::{Int32Type, Int64Type};
use arrow_array::{Array, ArrayRef, MapArray, RecordBatch, StructArray};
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
    fn contains(&self, field_id: i32) -> bool {
        match self {
            StatsFields::All => true,
            StatsFields::Only(ids) => ids.contains(&field_id),
        }
    }
}

fn column<'a>(columns: &'a StructArray, name: &str) -> Result<&'a ArrayRef> {
    columns
        .column_by_name(name)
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

/// The entries of a `map<int, long>` column in `row`, kept for `fields`.
fn long_map(
    map: &MapArray,
    row: usize,
    fields: StatsFields,
    name: &str,
) -> Result<HashMap<i32, u64>> {
    if map.is_null(row) {
        return Ok(HashMap::new());
    }
    let entries = map.value(row);
    let keys = entries.column(0).as_primitive::<Int32Type>();
    let values = entries.column(1).as_primitive::<Int64Type>();
    let mut out = HashMap::new();
    for i in 0..entries.len() {
        let key = keys.value(i);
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
    map: &MapArray,
    row: usize,
    schema: &Schema,
    fields: StatsFields,
) -> Result<HashMap<i32, Datum>> {
    if map.is_null(row) {
        return Ok(HashMap::new());
    }
    let entries = map.value(row);
    let keys = entries.column(0).as_primitive::<Int32Type>();
    let values = entries.column(1).as_binary::<i32>();
    let mut out = HashMap::new();
    for i in 0..entries.len() {
        let key = keys.value(i);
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
    column_sizes: &'a MapArray,
    value_counts: &'a MapArray,
    null_value_counts: &'a MapArray,
    nan_value_counts: &'a MapArray,
    lower_bounds: &'a MapArray,
    upper_bounds: &'a MapArray,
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
    /// Resolves the columns of `batch`, whose partition column has
    /// `partition_type`.
    pub(crate) fn try_new(batch: &'a RecordBatch, partition_type: &StructType) -> Result<Self> {
        let data_file = batch_column(batch, "data_file")?.as_struct();
        let map = |name: &str| -> Result<&'a MapArray> {
            column(data_file, name)?
                .as_map_opt()
                .ok_or_else(|| invalid_data!("manifest column {name} is not a map"))
        };
        Ok(Self {
            status: batch_column(batch, "status")?,
            snapshot_id: batch_column(batch, "snapshot_id")?,
            sequence_number: batch_column(batch, "sequence_number")?,
            file_sequence_number: batch_column(batch, "file_sequence_number")?,
            content: column(data_file, "content")?,
            file_path: column(data_file, "file_path")?,
            file_format: column(data_file, "file_format")?,
            partitions: arrow_struct_to_literal(column(data_file, "partition")?, partition_type)?,
            record_count: column(data_file, "record_count")?,
            file_size_in_bytes: column(data_file, "file_size_in_bytes")?,
            column_sizes: map("column_sizes")?,
            value_counts: map("value_counts")?,
            null_value_counts: map("null_value_counts")?,
            nan_value_counts: map("nan_value_counts")?,
            lower_bounds: map("lower_bounds")?,
            upper_bounds: map("upper_bounds")?,
            key_metadata: column(data_file, "key_metadata")?,
            split_offsets: column(data_file, "split_offsets")?,
            equality_ids: column(data_file, "equality_ids")?,
            sort_order_id: column(data_file, "sort_order_id")?,
            first_row_id: column(data_file, "first_row_id")?,
            referenced_data_file: column(data_file, "referenced_data_file")?,
            content_offset: column(data_file, "content_offset")?,
            content_size_in_bytes: column(data_file, "content_size_in_bytes")?,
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
            column_sizes: long_map(self.column_sizes, row, fields, "column_sizes")?,
            value_counts: long_map(self.value_counts, row, fields, "value_counts")?,
            null_value_counts: long_map(self.null_value_counts, row, fields, "null_value_counts")?,
            nan_value_counts: long_map(self.nan_value_counts, row, fields, "nan_value_counts")?,
            lower_bounds: bounds(self.lower_bounds, row, schema, fields)?,
            upper_bounds: bounds(self.upper_bounds, row, schema, fields)?,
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
    let manifest_path = batch_column(batch, "manifest_path")?.as_string::<i32>();
    let partitions = batch_column(batch, "partitions")?.as_list::<i32>();
    let key_metadata = batch_column(batch, "key_metadata")?.as_binary::<i32>();
    let count = |name: &str, row: usize| -> Result<Option<u32>> {
        opt_i32(batch_column(batch, name)?, row)
            .map(|v| u32::try_from(v).map_err(|_| invalid_data!("{name} is negative: {v}")))
            .transpose()
    };
    let rows = |name: &str, row: usize| -> Result<Option<u64>> {
        opt_i64(batch_column(batch, name)?, row)
            .map(|v| unsigned(v, name))
            .transpose()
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
                manifest_length: required(
                    opt_i64(batch_column(batch, "manifest_length")?, row),
                    "manifest_length",
                )?,
                partition_spec_id: required(
                    opt_i32(batch_column(batch, "partition_spec_id")?, row),
                    "partition_spec_id",
                )?,
                content: ManifestContentType::try_from(required(
                    opt_i32(batch_column(batch, "content")?, row),
                    "content",
                )?)?,
                sequence_number: required(
                    opt_i64(batch_column(batch, "sequence_number")?, row),
                    "sequence_number",
                )?,
                min_sequence_number: required(
                    opt_i64(batch_column(batch, "min_sequence_number")?, row),
                    "min_sequence_number",
                )?,
                added_snapshot_id: required(
                    opt_i64(batch_column(batch, "added_snapshot_id")?, row),
                    "added_snapshot_id",
                )?,
                added_files_count: count("added_files_count", row)?,
                existing_files_count: count("existing_files_count", row)?,
                deleted_files_count: count("deleted_files_count", row)?,
                added_rows_count: rows("added_rows_count", row)?,
                existing_rows_count: rows("existing_rows_count", row)?,
                deleted_rows_count: rows("deleted_rows_count", row)?,
                partitions: summaries,
                key_metadata: key_metadata
                    .is_valid(row)
                    .then(|| key_metadata.value(row).to_vec()),
                first_row_id: opt_i64(batch_column(batch, "first_row_id")?, row)
                    .map(|v| unsigned(v, "first_row_id"))
                    .transpose()?,
            })
        })
        .collect()
}
