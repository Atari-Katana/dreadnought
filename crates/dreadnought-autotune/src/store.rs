use crate::space::{KernelTileConfig, TuningKey};
use ahash::AHashMap;
use redb::{Database, ReadableTable, TableDefinition};
use serde::{Deserialize, Serialize};
use std::path::Path;

const AUTOTUNE_TABLE: TableDefinition<&str, &str> = TableDefinition::new("autotune_profiles_v1");

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct TunedProfileRecord {
    pub key: TuningKey,
    pub winner: KernelTileConfig,
    /// Median kernel latency in microseconds across timed iterations.
    pub median_latency_us: f64,
    /// Effective achieved bandwidth/throughput score (GB/s or TFLOP/s).
    pub throughput_score: f64,
    pub candidates_tested: usize,
}

#[derive(Debug, thiserror::Error)]
pub enum AutotuneStoreError {
    #[error("redb database error: {0}")]
    Database(#[from] redb::DatabaseError),
    #[error("redb general error: {0}")]
    Redb(Box<redb::Error>),
    #[error("redb transaction error: {0}")]
    Transaction(Box<redb::TransactionError>),
    #[error("redb table error: {0}")]
    Table(#[from] redb::TableError),
    #[error("redb storage error: {0}")]
    Storage(#[from] redb::StorageError),
    #[error("redb commit error: {0}")]
    Commit(#[from] redb::CommitError),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
}

impl From<redb::Error> for AutotuneStoreError {
    fn from(err: redb::Error) -> Self {
        Self::Redb(Box::new(err))
    }
}

impl From<redb::TransactionError> for AutotuneStoreError {
    fn from(err: redb::TransactionError) -> Self {
        Self::Transaction(Box::new(err))
    }
}

pub struct ProfileStore {
    db: Database,
}

impl ProfileStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, AutotuneStoreError> {
        let db = Database::create(path)?;
        let write_txn = db.begin_write()?;
        {
            let _ = write_txn.open_table(AUTOTUNE_TABLE)?;
        }
        write_txn.commit()?;
        Ok(Self { db })
    }

    pub fn upsert_profile(&self, record: &TunedProfileRecord) -> Result<(), AutotuneStoreError> {
        let storage_key = record.key.to_storage_key();
        let payload = serde_json::to_string(record)?;
        let write_txn = self.db.begin_write()?;
        {
            let mut table = write_txn.open_table(AUTOTUNE_TABLE)?;
            table.insert(storage_key.as_str(), payload.as_str())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn get_profile(
        &self,
        key: &TuningKey,
    ) -> Result<Option<TunedProfileRecord>, AutotuneStoreError> {
        let storage_key = key.to_storage_key();
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(AUTOTUNE_TABLE)?;
        if let Some(guard) = table.get(storage_key.as_str())? {
            let rec: TunedProfileRecord = serde_json::from_str(guard.value())?;
            return Ok(Some(rec));
        }
        Ok(None)
    }

    /// Bulk-loads all persisted profiles matching `hw_sig` on engine startup.
    pub fn load_all_for_hardware(
        &self,
        hw_sig: u64,
    ) -> Result<AHashMap<TuningKey, TunedProfileRecord>, AutotuneStoreError> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(AUTOTUNE_TABLE)?;
        let mut out = AHashMap::new();
        for entry in table.iter()? {
            let (_k, v) = entry?;
            let rec: TunedProfileRecord = serde_json::from_str(v.value())?;
            if rec.key.hw_sig == hw_sig {
                out.insert(rec.key.clone(), rec);
            }
        }
        Ok(out)
    }
}
