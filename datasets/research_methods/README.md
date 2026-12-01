# Research-methods teaching excerpts

This supplementary training collection contains 15 lessons from four Carpentries curricula. The selected paragraphs cover research data organization, reproducible queries, data types, plotting, spreadsheet quality control and programming style. On 1 December 2026 the curated selection yielded 2,633 whitespace-delimited words and 15,381 UTF-8 bytes. All four curricula are in the training split.

The lock records each source commit, license-page SHA-256, episode SHA-256 and reviewed 1-based inclusive line ranges. Selection was performed by reading the actual pinned paragraphs. The release contains only author-written instructional prose. It excludes example programs, datasets, figures, quoted passages, email addresses and problem answer keys. The replay joins wrapped lines and strips Markdown emphasis. Each manifest row retains the title, source URL, copyright credit, license URL, adaptation notice and output SHA-256.

| Curriculum | Instructional rights evidence |
| --- | --- |
| R for ecology | [Pinned R ecology license](https://github.com/datacarpentry/R-ecology-lesson/blob/4b7e68a6f4cf79a7635a812aa67b3f5341bdf289/LICENSE.md) |
| SQL for ecology | [Pinned SQL ecology license](https://github.com/datacarpentry/sql-ecology-lesson/blob/f04d588e3f2c2bb2169b1b1b3473cd6daaadb317/LICENSE.md) |
| Plotting and programming in Python | [Pinned Software Carpentry license](https://github.com/swcarpentry/python-novice-gapminder/blob/f0a25e447b0eb90672fc63f56ccc06b6f718dee8/LICENSE.md) |
| Spreadsheet organization for ecologists | [Pinned spreadsheet ecology license](https://github.com/datacarpentry/spreadsheet-ecology-lesson/blob/56957b89e3ef57756459761d69a44d4b46f9c571/LICENSE.md) |

Each notice explicitly licenses instructional materials under Creative Commons Attribution 4.0 and requests credit to The Carpentries. Keep each source's complete attribution with the training data and downstream exports. The notices describe separate licenses for software. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

Run from the repository root with a new output path. The first command fetches missing inputs. The second command replays the same selection offline from the verified local cache.

```sh
python datasets/research_methods/prepare.py --cache reports/method-upstream --out reports/method-sources --download
python datasets/research_methods/prepare.py --cache reports/method-upstream --out reports/method-replay
python -m unittest datasets.research_methods.test_prepare
```

The extracted text files reside next to `sources.json`. The reference manifest has SHA-256 `2624c0215c91862fa0b5aadeea712e388fb6d2a79f0daa9ea656e5d7738cfe07`. The corpus builder can verify it with `medha_local_llm.science_corpus.reviewed_sources`.
