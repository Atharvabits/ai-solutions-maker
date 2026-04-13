# BITSAT PFT — full tests export (AI-readable)

This folder was generated from `bitsat-first-5-tests-with-local-images.json`.

**S3 Access Denied:** Raw `https://…amazonaws.com/…` URLs are often private. Run `npx sst shell --stage=preview -- npx tsx scripts/materialize-pft-export-images.ts` first to download objects into `pft-full-tests/_s3-mirror/`, then re-run this script so images use relative paths.

## Layout

- `test-NN-pft/` — one directory per full PFT test.
- `test-NN-pft/questions/qNNN.md` — one file per question (YAML frontmatter + markdown).
- `test-NN-pft/images/` — PNG files extracted from inline base64 images in stems/solutions.
- `_s3-mirror/` — files fetched from S3 (after materialize); referenced with relative paths from each `questions/q*.md`.

## Meta (source)

```json
{
  "sourceUrl": "https://learn.phodu.club/learn/548f741a-f084-4c58-845d-b7632879dba2/de53311e-ac7f-4357-ae19-996dadb9c2c1",
  "bundleId": "548f741a-f084-4c58-845d-b7632879dba2",
  "contentId": "de53311e-ac7f-4357-ae19-996dadb9c2c1",
  "contentType": "testSeries",
  "bitsatQuizCountTotal": 15,
  "exportedTests": 5,
  "exportLimit": 5
}
```
