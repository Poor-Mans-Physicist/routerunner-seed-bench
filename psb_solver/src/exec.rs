pub struct Exec {
    pool: Option<rayon::ThreadPool>,
    pub threads: usize,
    pub sparse: bool,
    pub force_rows: Option<bool>,
}

impl Exec {
    pub fn new(threads: usize, sparse: bool) -> Result<Exec, String> {
        if threads == 0 {
            return Err("Exec: threads must be at least 1".to_string());
        }
        let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().map_err(|e| format!("Exec: thread pool: {}", e))?;
        Ok(Exec { pool: Some(pool), threads, sparse, force_rows: None })
    }

    pub fn serial(sparse: bool) -> Exec {
        Exec { pool: None, threads: 1, sparse, force_rows: None }
    }

    pub fn install<R: Send>(&self, f: impl FnOnce() -> R + Send) -> R {
        match &self.pool {
            Some(p) => p.install(f),
            None => f(),
        }
    }

    pub fn split(&self, len: usize) -> bool {
        self.threads > 1 && len >= 8192
    }
}
