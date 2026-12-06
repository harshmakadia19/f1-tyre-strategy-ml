"""Run the whole pipeline end to end.

    python -m scripts.run_all            # uses cached data and tuned params
    python -m scripts.run_all --retune   # re-run hyper-parameter search
"""
import sys
import time

from src import config, experiments
from src.cleaning import drop_wet_races
from src.data_loader import download_all, load_raw
from src.features import add_race_context, build_all

if __name__ == "__main__":
    t0 = time.time()
    if not any(config.RAW_DIR.glob("*.parquet")):
        download_all()
    raw = load_raw()
    deg, pit, log = build_all(raw)
    deg.to_parquet(config.PROCESSED_DIR / "deg.parquet")
    pit.to_parquet(config.PROCESSED_DIR / "pit.parquet")
    log.to_csv(config.RESULTS_DIR / "cleaning_log.csv", index=False)
    print(f"deg table {len(deg):,} laps | pit table {len(pit):,} laps")
    params = experiments.get_params(deg, pit, retune="--retune" in sys.argv)
    print("E1"); print(experiments.run_e1(deg, params["degradation"])[0])
    print("E2"); print(experiments.run_e2(deg, params["degradation"])[0])
    print("E3"); print(experiments.run_e3(deg, params["degradation"]))
    print("E4"); print(experiments.run_e4(deg, params["degradation"]).groupby("model")[["MAE", "R2"]].mean())
    print("Fuel"); print(experiments.fuel_sensitivity(raw, params["degradation"]))
    print("E5"); print(experiments.run_e5(pit, params)[0])
    ctx = add_race_context(drop_wet_races(raw))
    e6, sim_model = experiments.run_e6(deg, ctx, params)
    print("E6"); print(e6.pivot(index="EventName", columns="multiplier", values="best_stops"))
    e6b, _ = experiments.run_e6(deg, ctx, params, scale_caps=False, model=sim_model)
    print("E6 fixed caps"); print(e6b.groupby("multiplier")["best_stops"].value_counts().unstack())
    print("Ablation"); print(experiments.run_ablation(deg, params["degradation"]))
    print(f"Finished in {(time.time()-t0)/60:.1f} min")
