//! What each element was separated with, beside the stems.
//!
//! The machines of a run have their own batch sizes, and a stem outlives the
//! run that made it: the settings of the run that uses it do not say how it
//! was made. They are written down as each pass is, so an interrupted
//! separation still knows what made the elements it finished.

use super::Stage;
use crate::config::Inference;
use crate::job::{Job, MadeWith};
use crate::{Error, Result};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::Mutex;

/// By element, the settings of each pass it came out of.
type Made = BTreeMap<String, BTreeMap<String, Inference>>;

pub(super) struct Record {
    path: PathBuf,
    made: Mutex<Made>,
}

impl Record {
    /// What an earlier run wrote down; nothing if none did, or if it does
    /// not read.
    pub(super) fn open(job: &Job, stage: Stage) -> Self {
        let path = job
            .separate_dir()
            .join(format!("{}.json", stage.record_name()));
        let made = fs::read(&path)
            .ok()
            .and_then(|text| serde_json::from_slice(&text).ok())
            .unwrap_or_default();
        Self {
            path,
            made: Mutex::new(made),
        }
    }

    /// `pass` is about to be written for `elements`, separated with
    /// `inference`. Before the stems: one that is there is always in here,
    /// and one that never came is made again, and written down again.
    pub(super) fn add<'a>(
        &self,
        elements: impl Iterator<Item = &'a str>,
        pass: &str,
        inference: Inference,
    ) -> Result<()> {
        let mut made = self.made.lock().unwrap_or_else(|p| p.into_inner());
        for element in elements {
            made.entry(element.to_string())
                .or_default()
                .insert(pass.to_string(), inference);
        }
        let text = serde_json::to_vec(&*made)
            .map_err(|e| Error::msg(format!("{}: {e}", self.path.display())))?;
        let part = self.path.with_extension("json.part");
        fs::write(&part, text).map_err(|e| Error::io(&part, e))?;
        fs::rename(&part, &self.path).map_err(|e| Error::io(&self.path, e))
    }

    /// The settings `elements` were made with, `before` standing for those
    /// that are not in here.
    pub(super) fn made_with(&self, elements: &[String], before: &[MadeWith]) -> Vec<MadeWith> {
        let made = self.made.lock().unwrap_or_else(|p| p.into_inner());
        let mut groups: Vec<MadeWith> = Vec::new();
        for element in elements {
            let settings: Vec<Inference> = match made.get(element) {
                Some(passes) => passes.values().copied().collect(),
                None => before
                    .iter()
                    .filter(|group| group.elements.contains(element))
                    .map(|group| group.inference)
                    .collect(),
            };
            for inference in settings {
                match groups.iter_mut().find(|g| g.inference == inference) {
                    Some(group) if group.elements.contains(element) => {}
                    Some(group) => group.elements.push(element.clone()),
                    None => groups.push(MadeWith {
                        inference,
                        elements: vec![element.clone()],
                    }),
                }
            }
        }
        groups
    }
}
