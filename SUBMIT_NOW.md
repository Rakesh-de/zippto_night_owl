# Zippto Night Owl - final submission checklist

## Local verification already completed

- `python src/run_pipeline.py` regenerated all processed tables and the 12 answers.
- `python src/validate_outputs.py` passed all 14 acceptance checks.
- `analysis.ipynb` was executed and saved with cell outputs.
- `generate_report.py` regenerated `docs/report.pdf`, `docs/report.md`, and `docs/answers_and_queries.csv`.
- The dashboard's data-loading, filters, KPI calculations, and city/hour-band calculations were smoke-tested with mocked Streamlit UI functions.

## Remaining account actions

1. Create a **new public** GitHub repository after the challenge unlock time.
2. Upload/push the contents of this project folder (not the outer ZIP) to the repository root.
3. Deploy `app.py` through Streamlit Community Cloud. Choose the repository, `main` branch and `app.py` as the entrypoint.
4. Copy the public repository, `*.streamlit.app` dashboard and GitHub PDF URLs into the challenge form.
5. Test each URL from an incognito/logged-out browser.

## Git command route (run from this project folder)

```bash
git init
git add .
git commit -m "Complete Zippto Night Owl analysis"
git branch -M main
git remote add origin https://github.com/<your-username>/<your-repository>.git
git push -u origin main
```

If Git asks for an identity, configure your real GitHub commit name and email first. Do not place a password or token in the repository or in this file.

## Submission text

See `docs/submission_text.md` for the three-line description. The report explicitly discloses AI assistance. Do not tick an attestation saying the work was entirely unaided if that would be inaccurate under the challenge rules.

## Not claimed as complete

The GitHub repo and hosted dashboard have not been published from this workspace. DuckDB SQL runtime execution could not be performed here because the DuckDB package could not be installed in the offline build environment; use `python src/run_sql.py` after installing `requirements.txt`.
