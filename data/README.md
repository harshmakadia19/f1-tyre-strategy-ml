# Generated data

Data files are not committed to git. From the repository root, with the
project's virtual environment activated, recreate them with:

```bash
python -m scripts.download_data   # data/raw/<season>_<event>.parquet, about 1 minute per season
python -m scripts.run_all         # downloads data if needed, then builds tables and runs experiments
```
