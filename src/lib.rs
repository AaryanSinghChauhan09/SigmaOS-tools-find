#![forbid(unsafe_code)]
//! SigmaOS Tools Find - Local semantic and lexical file search engine.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

/// Indexed document record.
#[derive(Debug, Clone)]
pub struct SearchDocument {
    pub path: PathBuf,
    pub title: String,
    pub content: String,
    pub embedding: Vec<f32>,
}

/// Search match result.
#[derive(Debug, Clone, PartialEq)]
pub struct SearchHit {
    pub path: PathBuf,
    pub score: f32,
    pub snippet: String,
}

/// Tools Find search index.
#[derive(Debug, Clone, Default)]
pub struct SearchIndex {
    docs: Vec<SearchDocument>,
    word_index: HashMap<String, Vec<usize>>,
}

impl SearchIndex {
    pub fn new() -> Self {
        Self {
            docs: Vec::new(),
            word_index: HashMap::new(),
        }
    }

    pub fn index_doc<P: AsRef<Path>>(
        &mut self,
        path: P,
        title: &str,
        content: &str,
        embedding: Vec<f32>,
    ) {
        let idx = self.docs.len();
        let doc = SearchDocument {
            path: path.as_ref().to_path_buf(),
            title: title.to_string(),
            content: content.to_string(),
            embedding,
        };

        for word in content.split_whitespace().chain(title.split_whitespace()) {
            let clean = word
                .to_lowercase()
                .chars()
                .filter(|c| c.is_alphanumeric())
                .collect::<String>();
            if !clean.is_empty() {
                self.word_index.entry(clean).or_default().push(idx);
            }
        }

        self.docs.push(doc);
    }

    /// Lexical keyword search.
    pub fn search_lexical(&self, query: &str) -> Vec<SearchHit> {
        let terms: Vec<String> = query
            .split_whitespace()
            .map(|s| {
                s.to_lowercase()
                    .chars()
                    .filter(|c| c.is_alphanumeric())
                    .collect()
            })
            .filter(|s: &String| !s.is_empty())
            .collect();

        if terms.is_empty() {
            return Vec::new();
        }

        let mut doc_scores: HashMap<usize, f32> = HashMap::new();
        for term in &terms {
            if let Some(hits) = self.word_index.get(term) {
                for &doc_idx in hits {
                    *doc_scores.entry(doc_idx).or_insert(0.0) += 1.0;
                }
            }
        }

        let mut results: Vec<SearchHit> = doc_scores
            .into_iter()
            .map(|(idx, score)| {
                let doc = &self.docs[idx];
                SearchHit {
                    path: doc.path.clone(),
                    score,
                    snippet: doc.content.chars().take(80).collect(),
                }
            })
            .collect();

        results.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        results
    }

    /// Cosine similarity vector search.
    pub fn search_semantic(&self, query_emb: &[f32], top_k: usize) -> Vec<SearchHit> {
        if query_emb.is_empty() {
            return Vec::new();
        }

        let mut hits: Vec<SearchHit> = self
            .docs
            .iter()
            .map(|doc| {
                let score = cosine_similarity(query_emb, &doc.embedding);
                SearchHit {
                    path: doc.path.clone(),
                    score,
                    snippet: doc.content.chars().take(80).collect(),
                }
            })
            .collect();

        hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        hits.truncate(top_k);
        hits
    }
}

fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0;
    let mut norm_a = 0.0;
    let mut norm_b = 0.0;
    for (x, y) in a.iter().zip(b.iter()) {
        dot += x * y;
        norm_a += x * x;
        norm_b += y * y;
    }
    if norm_a == 0.0 || norm_b == 0.0 {
        0.0
    } else {
        dot / (norm_a.sqrt() * norm_b.sqrt())
    }
}

// ============================================================================
// PERSISTENCE + SCANNING (real filesystem indexing)
// ============================================================================

/// Magic header for the on-disk index format.
const INDEX_MAGIC: &[u8; 8] = b"SIGFIND1";

/// Default embedding dimensionality for hashed bag-of-words vectors.
pub const EMBED_DIMS: usize = 64;

/// Build a deterministic hashed bag-of-words embedding for `text`.
/// Words hash into `EMBED_DIMS` buckets (signed by a second hash),
/// L2-normalized — enough for cosine similarity to mean something.
pub fn text_embedding(text: &str) -> Vec<f32> {
    let mut v = vec![0.0f32; EMBED_DIMS];
    for word in text.split_whitespace() {
        let clean: String = word
            .to_lowercase()
            .chars()
            .filter(|c| c.is_alphanumeric())
            .collect();
        if clean.is_empty() {
            continue;
        }
        let h1 = fnv1a(&clean);
        let h2 = fnv1a(&format!("{clean}#sign"));
        let idx = (h1 as usize) % EMBED_DIMS;
        let sign = if h2 & 1 == 0 { 1.0 } else { -1.0 };
        v[idx] += sign;
    }
    let norm: f32 = v.iter().map(|x| x * x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in &mut v {
            *x /= norm;
        }
    }
    v
}

fn fnv1a(s: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in s.as_bytes() {
        h ^= *b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

impl SearchIndex {
    /// Number of indexed documents.
    pub fn len(&self) -> usize {
        self.docs.len()
    }

    /// Whether the index is empty.
    pub fn is_empty(&self) -> bool {
        self.docs.is_empty()
    }

    /// Iterate indexed documents.
    pub fn docs(&self) -> impl Iterator<Item = &SearchDocument> {
        self.docs.iter()
    }

    /// Rebuild `word_index` from `docs` (used after load).
    fn rebuild_word_index(&mut self) {
        self.word_index.clear();
        for (idx, doc) in self.docs.iter().enumerate() {
            for word in doc
                .content
                .split_whitespace()
                .chain(doc.title.split_whitespace())
            {
                let clean = word
                    .to_lowercase()
                    .chars()
                    .filter(|c| c.is_alphanumeric())
                    .collect::<String>();
                if !clean.is_empty() {
                    self.word_index.entry(clean).or_default().push(idx);
                }
            }
        }
    }

    /// Serialize the index to `path` (SIGFIND1 format).
    pub fn save_to<P: AsRef<Path>>(&self, path: P) -> std::io::Result<()> {
        let mut out = Vec::new();
        out.extend_from_slice(INDEX_MAGIC);
        out.extend_from_slice(&(self.docs.len() as u64).to_le_bytes());
        for d in &self.docs {
            let p = d.path.to_string_lossy().into_owned();
            out.extend_from_slice(&(p.len() as u32).to_le_bytes());
            out.extend_from_slice(p.as_bytes());
            let t = d.title.clone();
            out.extend_from_slice(&(t.len() as u32).to_le_bytes());
            out.extend_from_slice(t.as_bytes());
            out.extend_from_slice(&(d.content.len() as u64).to_le_bytes());
            out.extend_from_slice(d.content.as_bytes());
            out.extend_from_slice(&(d.embedding.len() as u32).to_le_bytes());
            for f in &d.embedding {
                out.extend_from_slice(&f.to_le_bytes());
            }
        }
        std::fs::write(path, out)
    }

    /// Load an index written by `save_to`.
    pub fn load_from<P: AsRef<Path>>(path: P) -> std::io::Result<Self> {
        use std::io::{Error, ErrorKind, Read};
        let mut f = std::fs::File::open(path)?;
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        if &magic != INDEX_MAGIC {
            return Err(Error::new(ErrorKind::InvalidData, "bad index magic"));
        }
        let mut nbuf = [0u8; 8];
        f.read_exact(&mut nbuf)?;
        let n = u64::from_le_bytes(nbuf) as usize;
        let mut idx = Self::new();
        idx.docs.reserve(n);
        for _ in 0..n {
            let mut lb = [0u8; 4];
            f.read_exact(&mut lb)?;
            let plen = u32::from_le_bytes(lb) as usize;
            let mut pbuf = vec![0u8; plen];
            f.read_exact(&mut pbuf)?;
            f.read_exact(&mut lb)?;
            let tlen = u32::from_le_bytes(lb) as usize;
            let mut tbuf = vec![0u8; tlen];
            f.read_exact(&mut tbuf)?;
            let mut cb = [0u8; 8];
            f.read_exact(&mut cb)?;
            let clen = u64::from_le_bytes(cb) as usize;
            let mut cbuf = vec![0u8; clen];
            f.read_exact(&mut cbuf)?;
            f.read_exact(&mut lb)?;
            let elen = u32::from_le_bytes(lb) as usize;
            let mut emb = Vec::with_capacity(elen);
            for _ in 0..elen {
                let mut fb = [0u8; 4];
                f.read_exact(&mut fb)?;
                emb.push(f32::from_le_bytes(fb));
            }
            idx.docs.push(SearchDocument {
                path: PathBuf::from(String::from_utf8_lossy(&pbuf).as_ref()),
                title: String::from_utf8_lossy(&tbuf).into_owned(),
                content: String::from_utf8_lossy(&cbuf).into_owned(),
                embedding: emb,
            });
        }
        idx.rebuild_word_index();
        Ok(idx)
    }
}

/// Recursively scan `root` for indexable files.
///
/// * `exts`: allowed extensions (lowercase, no dot); empty = all.
/// * `max_bytes`: skip files larger than this (0 = unlimited).
/// * `max_content`: truncate stored content to this many bytes.
/// * Skips hidden files/dirs, symlinks, and binary-looking content
///   (NUL byte in first 8KiB).
pub fn scan_dir(
    root: &Path,
    exts: &[String],
    max_bytes: u64,
    max_content: usize,
) -> std::io::Result<Vec<SearchDocument>> {
    let mut docs = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let rd = match std::fs::read_dir(&dir) {
            Ok(r) => r,
            Err(_) => continue,
        };
        for e in rd.flatten() {
            let p = e.path();
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with('.') {
                continue;
            }
            let ft = match e.file_type() {
                Ok(t) => t,
                Err(_) => continue,
            };
            if ft.is_symlink() {
                continue;
            }
            if ft.is_dir() {
                stack.push(p);
                continue;
            }
            if !ft.is_file() {
                continue;
            }
            if !exts.is_empty() {
                let ext = p
                    .extension()
                    .map(|x| x.to_string_lossy().to_lowercase())
                    .unwrap_or_default();
                if !exts.iter().any(|x| x == &ext) {
                    continue;
                }
            }
            let meta = match e.metadata() {
                Ok(m) => m,
                Err(_) => continue,
            };
            if max_bytes > 0 && meta.len() > max_bytes {
                continue;
            }
            // Simpler correct path: read whole file when small enough.
            let data = match std::fs::read(&p) {
                Ok(d) => d,
                Err(_) => continue,
            };
            if data[..data.len().min(8192)].contains(&0) {
                continue; // binary
            }
            let content = String::from_utf8_lossy(&data);
            let truncated: String = content.chars().take(max_content.max(1)).collect();
            let title = p
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or_default();
            let emb_text = format!("{title} {}", &truncated[..truncated.len().min(4096)]);
            docs.push(SearchDocument {
                path: p.clone(),
                title,
                content: truncated,
                embedding: text_embedding(&emb_text),
            });
        }
    }
    docs.sort_by(|a, b| a.path.cmp(&b.path));
    Ok(docs)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn search_ranking_aaa() {
        // Arrange
        let mut idx = SearchIndex::new();
        idx.index_doc(
            "/home/user/beach.png",
            "Beach Vacation",
            "A happy dog playing on the sunny ocean beach sand.",
            vec![0.9, 0.1, 0.0],
        );
        idx.index_doc(
            "/home/user/lease.pdf",
            "Apartment Lease Contract",
            "Pet policy and dog rules for apartment residents.",
            vec![0.1, 0.9, 0.0],
        );

        // Act - Lexical search
        let hits = idx.search_lexical("dog beach");

        // Assert
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].path, PathBuf::from("/home/user/beach.png"));
        assert!(hits[0].score >= hits[1].score);

        // Act - Semantic search
        let sem_hits = idx.search_semantic(&[0.85, 0.15, 0.0], 1);
        assert_eq!(sem_hits[0].path, PathBuf::from("/home/user/beach.png"));
        assert!(sem_hits[0].score > 0.9);
    }
}

#[cfg(test)]
mod tools_find_extra_tests {
    use super::*;

    #[test]
    fn test_empty_query_search_aaa() {
        // Arrange
        let mut idx = SearchIndex::new();
        idx.index_doc("/a.txt", "Title", "Some content", vec![0.5]);
        // Act
        let hits_lex = idx.search_lexical("");
        let hits_sem = idx.search_semantic(&[], 5);
        // Assert
        assert!(hits_lex.is_empty());
        assert!(hits_sem.is_empty());
    }

    #[test]
    fn test_zero_vector_similarity_aaa() {
        // Arrange & Act
        let score = cosine_similarity(&[0.0, 0.0], &[0.0, 0.0]);
        // Assert
        assert_eq!(score, 0.0);
    }

    #[test]
    fn test_dimension_mismatch_similarity_aaa() {
        // Arrange & Act
        let score = cosine_similarity(&[1.0, 0.0], &[1.0, 0.0, 0.0]);
        // Assert
        assert_eq!(score, 0.0);
    }
}
