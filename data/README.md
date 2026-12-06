# data/

Not committed to git. Recreate with:

```bash
python -m scripts.download_data   # data/raw/<season>_<event>.parquet, one file per race (~1 min per season)
python -m scripts.run_all         # data/processed/deg.parquet and pit.parquet + all experiments
```
