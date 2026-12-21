# stamps

Timestamps of commits of `main`, one folder per commit (the first 12 characters of its id).  A commit cannot carry
its own digest, so the folder of a stamped commit is added by the commit right after it: the stamped commit is the
parent of the commit that adds its folder.  (The folders made before 2026-12-21 were kept in a separate branch
`stamps` until then; each was added some time after its commit.)

- `manifest.txt`: the sha256 of the commit's `git archive --format=tar <commit>` and of each of its files, with the
  commit and tree ids.  Check it with `git archive --format=tar <commit> | sha256sum` and `git show <commit>:<path> |
  sha256sum`.
- `freetsa.tsr`, `digicert.tsr`: RFC 3161 timestamps of the manifest (`request.tsq` is the query; the `.txt` files are
  `openssl ts -reply -text` of them).  Verify: `openssl ts -verify -in freetsa.tsr -data manifest.txt -CAfile
  <FreeTSA cacert.pem> -untrusted <FreeTSA tsa.crt>`.
- `manifest.txt.ots`: an OpenTimestamps proof of the manifest.  Verify: `ots verify manifest.txt.ots`.

Written with Claude (AI).
