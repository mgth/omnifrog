//! Shell scripts standing in for the programs a run drives, for the tests.

use std::fs;
use std::io::{ErrorKind, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Duration;

/// A directory of scripts, removed with everything in it when the test
/// ends, whether it passed or not.
pub(crate) struct Tools(PathBuf);

impl Tools {
    pub(crate) fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("omnifrog-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    pub(crate) fn dir(&self) -> &Path {
        &self.0
    }

    /// An `sh` script of this body, ready to run.
    ///
    /// Tests run side by side and start programs: one that forks while the
    /// script is being written holds it open for writing until its own
    /// program starts, and until then nothing can run the script
    /// (`ETXTBSY`). So it is run here, to no effect, until it does. Nobody
    /// opens it for writing after that.
    ///
    /// One named harlettizer takes any option, and says of a master that is
    /// not there what [`crate::judge`] waits for.
    pub(crate) fn script(&self, name: &str, body: &str) -> PathBuf {
        let body = match name.starts_with("harlettizer") {
            true => format!(
                "case \"$2\" in */no-such-master.atmos) echo \"harlettizer: $2: not there\" >&2; \
                 exit 1 ;; esac\n{body}"
            ),
            false => body.to_string(),
        };
        let path = self.0.join(name);
        let mut file = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .mode(0o700)
            .open(&path)
            .unwrap();
        write!(
            file,
            "#!/bin/sh\nif [ \"$1\" = --ready ]; then exit; fi\n{body}\n"
        )
        .unwrap();
        drop(file);
        for _ in 0..1000 {
            match Command::new(&path)
                .arg("--ready")
                .stdin(Stdio::null())
                .status()
            {
                Ok(status) => {
                    assert!(status.success(), "{}: {status}", path.display());
                    return path;
                }
                Err(e) if e.kind() == ErrorKind::ExecutableFileBusy => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(e) => panic!("{}: {e}", path.display()),
            }
        }
        panic!("{} is still open for writing", path.display());
    }
}

impl Drop for Tools {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
