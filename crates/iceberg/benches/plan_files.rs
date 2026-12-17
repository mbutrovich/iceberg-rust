//! `plan_files` with the serde and Arrow manifest readers, cold and with a warm cache.

use std::collections::HashMap;

use criterion::{BenchmarkId, Criterion, criterion_group, criterion_main};
use futures::TryStreamExt;
use iceberg::expr::{Predicate, Reference};
use iceberg::memory::{MEMORY_CATALOG_WAREHOUSE, MemoryCatalogBuilder};
use iceberg::spec::{
    DataContentType, DataFileBuilder, DataFileFormat, Datum, FormatVersion, Literal, NestedField,
    PartitionSpec, PrimitiveType, Schema, Struct, Transform, Type,
};
use iceberg::table::Table;
use iceberg::transaction::{ApplyTransactionAction, Transaction};
use iceberg::{Catalog, CatalogBuilder, NamespaceIdent, TableCreation};

fn schema() -> Schema {
    let columns = [
        (1, "id", PrimitiveType::Long),
        (2, "category", PrimitiveType::Int),
        (3, "name", PrimitiveType::String),
        (4, "city", PrimitiveType::String),
        (5, "price", PrimitiveType::Double),
        (6, "score", PrimitiveType::Float),
        (7, "day", PrimitiveType::Date),
        (8, "ts", PrimitiveType::Timestamp),
        (9, "count", PrimitiveType::Long),
        (10, "flag", PrimitiveType::Boolean),
        (11, "comment", PrimitiveType::String),
        (12, "user_id", PrimitiveType::Long),
    ];
    Schema::builder()
        .with_fields(
            columns
                .into_iter()
                .map(|(id, name, ty)| NestedField::optional(id, name, Type::Primitive(ty)).into()),
        )
        .build()
        .unwrap()
}

fn bounds(i: i64) -> HashMap<i32, Datum> {
    HashMap::from([
        (1, Datum::long(i * 1000)),
        (2, Datum::int((i % 16) as i32)),
        (3, Datum::string(format!("name-{i:08}"))),
        (4, Datum::string(format!("city-{:04}", i % 500))),
        (5, Datum::double(i as f64 * 1.5)),
        (6, Datum::float(i as f32 * 0.5)),
        (7, Datum::date(19_000 + (i % 365) as i32)),
        (8, Datum::timestamp_micros(1_700_000_000_000_000 + i)),
        (9, Datum::long(i)),
        (10, Datum::bool(i % 2 == 0)),
        (11, Datum::string(format!("comment-{i:016}"))),
        (12, Datum::long(i * 7)),
    ])
}

fn counts(v: u64) -> HashMap<i32, u64> {
    (1..=12).map(|id| (id, v)).collect()
}

/// A table with `commits` fast appends of `files` data files each, so its
/// manifests have `files` entries each.
async fn table(warehouse: &str, commits: usize, files: usize) -> Table {
    let catalog = MemoryCatalogBuilder::default()
        .load(
            "memory",
            HashMap::from([(MEMORY_CATALOG_WAREHOUSE.to_string(), warehouse.to_string())]),
        )
        .await
        .unwrap();
    let namespace = NamespaceIdent::new("ns".to_string());
    catalog
        .create_namespace(&namespace, HashMap::new())
        .await
        .unwrap();
    let schema = schema();
    let spec = PartitionSpec::builder(schema.clone())
        .with_spec_id(0)
        .add_partition_field("category", "category", Transform::Identity)
        .unwrap()
        .build()
        .unwrap();
    let mut table = catalog
        .create_table(
            &namespace,
            TableCreation::builder()
                .name(format!("t{commits}x{files}"))
                .schema(schema)
                .partition_spec(spec.into_unbound())
                .format_version(FormatVersion::V2)
                .build(),
        )
        .await
        .unwrap();
    for commit in 0..commits {
        let data_files = (0..files).map(|f| (commit * files + f) as i64).map(|i| {
            DataFileBuilder::default()
                .content(DataContentType::Data)
                .file_path(format!("{warehouse}/data/{i:08}.parquet"))
                .file_format(DataFileFormat::Parquet)
                .partition(Struct::from_iter([Some(Literal::int((i % 16) as i32))]))
                .partition_spec_id(0)
                .record_count(100_000)
                .file_size_in_bytes(64 << 20)
                .column_sizes(counts(1 << 20))
                .value_counts(counts(100_000))
                .null_value_counts(counts(10))
                .nan_value_counts(HashMap::from([(5, 0), (6, 0)]))
                .lower_bounds(bounds(i))
                .upper_bounds(bounds(i + 1))
                .split_offsets(Some(vec![4]))
                .build()
                .unwrap()
        });
        let tx = Transaction::new(&table);
        let tx = tx
            .fast_append()
            .add_data_files(data_files)
            .apply(tx)
            .unwrap();
        table = tx.commit(&catalog).await.unwrap();
    }
    table
}

/// Plans a scan of `table` and returns the number of tasks.
async fn plan(table: &Table, filter: Option<Predicate>, arrow: bool) -> usize {
    let mut scan = table.scan().with_arrow_manifests(arrow);
    if let Some(filter) = filter {
        scan = scan.with_filter(filter);
    }
    let tasks: Vec<_> = scan
        .build()
        .unwrap()
        .plan_files()
        .await
        .unwrap()
        .try_collect()
        .await
        .unwrap();
    tasks.len()
}

/// A copy of `table` with its own cache of `cache_size_bytes`, where 0
/// disables caching.
fn with_cache(table: &Table, cache_size_bytes: u64) -> Table {
    let builder = table.clone().into_builder();
    match cache_size_bytes {
        0 => builder.disable_cache(),
        size => builder.cache_size_bytes(size),
    }
    .build()
    .unwrap()
}

/// Prints the Arrow memory of every manifest's decoded batches, which is what
/// the Arrow path caches.
async fn report_batch_memory(shape: &str, table: &Table) {
    let snapshot = table.metadata().current_snapshot().unwrap();
    let list = table.manifest_list_reader(snapshot).load().await.unwrap();
    let (mut file_bytes, mut batch_bytes, mut compact_bytes) = (0, 0, 0);
    for manifest_file in list.entries() {
        let bytes = table
            .file_io()
            .new_input(&manifest_file.manifest_path)
            .unwrap()
            .read()
            .await
            .unwrap();
        file_bytes += bytes.len();
        for batch in iceberg::arrow::read_manifest_entries(&bytes, manifest_file).unwrap() {
            let batch = batch.unwrap();
            batch_bytes += batch.get_array_memory_size();
            let indices = arrow_array::UInt32Array::from_iter_values(0..batch.num_rows() as u32);
            compact_bytes += arrow_select::take::take_record_batch(&batch, &indices)
                .unwrap()
                .get_array_memory_size();
        }
    }
    let manifests = list.entries().len();
    eprintln!(
        "{shape}: {manifests} manifests, {file_bytes} file bytes, {batch_bytes} batch bytes, {} batch bytes per manifest, {} compacted",
        batch_bytes / manifests,
        compact_bytes / manifests
    );
}

fn filters() -> [(&'static str, Option<Predicate>); 3] {
    [
        ("no_filter", None),
        (
            "metrics_filter",
            Some(Reference::new("count").less_than(Datum::long(10))),
        ),
        (
            "partition_filter",
            Some(Reference::new("category").equal_to(Datum::int(3))),
        ),
    ]
}

fn bench(c: &mut Criterion) {
    const MIB: u64 = 1 << 20;
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let dir = tempfile::TempDir::new().unwrap();
    let mut group = c.benchmark_group("plan_files");
    group.sample_size(20);
    // Many single-entry manifests, as fast appends write them, and a few
    // large manifests.
    for (shape, commits, files) in [("1000x1", 1_000, 1), ("10x1000", 10, 1_000)] {
        let warehouse = format!("{}/{shape}", dir.path().display());
        let table = rt.block_on(table(&warehouse, commits, files));
        rt.block_on(report_batch_memory(shape, &table));
        for (name, filter) in filters() {
            // Cold plans read every file. Warm plans reuse a table whose cache
            // an earlier plan filled: the default 32 MiB, or 1 GiB so every
            // manifest stays cached.
            let cases = [
                ("serde_cold", false, 0),
                ("arrow_cold", true, 0),
                ("serde_warm_32mib", false, 32 * MIB),
                ("arrow_warm_32mib", true, 32 * MIB),
                ("arrow_warm_1gib", true, 1024 * MIB),
            ];
            let mut tasks = Vec::new();
            for (reader, arrow, cache) in cases {
                let table = with_cache(&table, cache);
                tasks.push(rt.block_on(plan(&table, filter.clone(), arrow)));
                group.bench_function(BenchmarkId::new(format!("{shape}/{name}"), reader), |b| {
                    b.to_async(&rt).iter(|| plan(&table, filter.clone(), arrow))
                });
            }
            assert!(
                tasks.iter().all(|&n| n == tasks[0]),
                "{shape} {name}: {tasks:?}"
            );
            eprintln!("{shape} {name}: {} tasks", tasks[0]);
        }
    }
    group.finish();
}

criterion_group!(benches, bench);
criterion_main!(benches);
