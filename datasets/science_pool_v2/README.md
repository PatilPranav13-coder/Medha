# Scientific data pool toward one terabyte

The target is 1,000,000,000,000 bytes. On 3 December 2026 the Medha cloud pool held **28,924,527,194 verified source bytes** across 66 distinct files. The original 59 files accounted for 28,541,968,472 bytes. The new seven files contributed 382,558,722 bytes, including 491,950 bytes of publisher documentation and exclusion metadata. The derived QM9 table adds 7,540,585 bytes on disk and is excluded from these totals. The original inventory includes materials with source-specific use restrictions. [Original inventory](seed-inventory.json) · [Original data pool](../../docs/DATA_POOL_PILOT.md)

The first GitHub release batch contains the seven new source files, the derived QM9 table, source credits and verification metadata. The release is a draft accessible to repository collaborators with write access. Its status command reads GitHub's asset inventory, sizes and SHA-256 digests. It counts a multipart source only after every part and its completion receipt agree. [GitHub releases](https://github.com/PatilPranav13-coder/Medha/releases)

## What the first batch contains

| Collection | Scientific content | Verification |
| --- | --- | --- |
| QM9 | Atom coordinates and 15 computed properties for 133,885 small molecules. The derived CSV includes molecular formula, atom count and unit-labelled properties. | Confirmed all 133,885 record IDs. Excluded the 3,054 IDs flagged by the authors' geometry consistency check from the CSV, leaving 130,831. The source archive preserves the original records. |
| Materials | 1,103 two-dimensional crystal records, 25,513 elastic-tensor records and 21,900 rows of thermoelectric transport data. | Checked publisher sizes and hashes, read both ZIP members and parsed the transport table. Material identities may recur across these property collections. |
| Soft matter | One active-matter trajectory with 81 time points on a 256 × 256 grid. Fields include concentration, velocity and two tensor fields. | Verified the full HDF5 file against the pinned upstream SHA-256 and inspected field shapes. The file comes from the publisher's training split. |

The molecular and materials sources do not impose a Medha train/validation assignment. Reserve test systems before using them to measure generalization. The simulation arrays support numerical modeling and scientific tool use. Incorporating the arrays into language-model training requires a numerical encoder or a separately validated text transformation. [Credits and licences](SOURCE-CREDITS.md) · [QM9 pins](qm9.lock.json) · [Materials pins](materials.lock.json)

## What the terabyte catalog contains

The simulation lock identifies **146 distinct publisher files totaling 1,000,492,498,944 bytes**. Each has an immutable revision, upstream training split, size, SHA-256, dataset card and CC BY 4.0 attribution. The files span reaction–diffusion patterns, viscoelasticity, thermal convection, shear mixing, acoustic scattering, active matter, planetary fluid flow and radiative mixing. The catalog excludes upstream validation and test files. Its byte count includes the active-matter file in the first batch. Only files fetched and hashed count as collected. [Source lock](simulations.lock.json) · [Publisher cards](attribution)

## Collect or publish

From this repository checkout, the following downloads complete source files to a data volume. Rerunning verifies existing files and downloads missing ones. The full set requires just over 1 TB of data storage. Select a smaller batch with `--files N` or `--max-bytes N`.

```sh
python -m datasets.science_pool_v2.collect --root /data/medha --all
```

The upload-only route uses temporary storage for one source file and one release part at a time. It needs **at least 23 GB free** and an authenticated GitHub CLI identity with permission to upload assets to the Medha draft release. It verifies the entire source before upload, checks the uploaded part digests, writes the completion receipt last and resumes completed files on restart. An interrupted upload can be resumed by rerunning the command. The lock produces 617 payload assets plus 146 per-source receipts. Every part is at most 1.9 billion bytes. [GitHub release limits](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)

```sh
python -m datasets.science_pool_v2.release --scratch /data/medha-transfer --all
python -m datasets.science_pool_v2.release --status
```

For a multipart source, download the parts named in its receipt and concatenate them in receipt order. Verify the reassembled file against the source SHA-256 before opening it. Preserve the associated source card whenever redistributing the file.

To reproduce the QM9 property table, use the following command. It downloads and verifies the pinned source, exclusion list and documentation, and refuses to overwrite an existing output file.

```sh
python -m datasets.science_pool_v2.qm9 --root /data/medha --out /data/exports/qm9-characterized.csv.gz
```
