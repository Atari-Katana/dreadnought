use dreadnought_core::EnginePolicy;
use redb::{Database, ReadableTable, TableDefinition};
use std::path::Path;

const LINEAGE_TABLE: TableDefinition<u64, &str> = TableDefinition::new("rsi_policy_lineage");

#[derive(Debug, thiserror::Error)]
pub enum RsiStoreError {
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

impl From<redb::Error> for RsiStoreError {
    fn from(err: redb::Error) -> Self {
        Self::Redb(Box::new(err))
    }
}

impl From<redb::TransactionError> for RsiStoreError {
    fn from(err: redb::TransactionError) -> Self {
        Self::Transaction(Box::new(err))
    }
}

pub struct LineageStore {
    db: Database,
}

impl LineageStore {
    pub fn open(path: impl AsRef<Path>) -> Result<Self, RsiStoreError> {
        let db = Database::create(path)?;
        let write_txn = db.begin_write()?;
        {
            let _ = write_txn.open_table(LINEAGE_TABLE)?;
        }
        write_txn.commit()?;
        Ok(Self { db })
    }

    pub fn commit_generation(&self, policy: &EnginePolicy) -> Result<(), RsiStoreError> {
        let json = serde_json::to_string(policy)?;
        let write_txn = self.db.begin_write()?;
        {
            let mut table = write_txn.open_table(LINEAGE_TABLE)?;
            table.insert(policy.generation, json.as_str())?;
        }
        write_txn.commit()?;
        Ok(())
    }

    pub fn load_latest(&self) -> Result<Option<EnginePolicy>, RsiStoreError> {
        let read_txn = self.db.begin_read()?;
        let table = read_txn.open_table(LINEAGE_TABLE)?;
        let mut iter = table.iter()?;
        if let Some(Ok((_, val))) = iter.next_back() {
            let pol: EnginePolicy = serde_json::from_str(val.value())?;
            return Ok(Some(pol));
        }
        Ok(None)
    }
}
