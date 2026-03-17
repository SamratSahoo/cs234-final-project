import os
import numpy as np
import wandb
import matplotlib.pyplot as plt


class TimestepSeriesLogger:
    """Accumulates timestep/* scalar logs across epochs and emits multi-line charts.

    Expects keys of the form:
      - timestep/<label>_tN
      - timestep/<label>/tN
    """

    def __init__(self, base_prefix: str = "timestep/"):
        self.base_prefix = base_prefix
        self.store = dict()  # label -> step_id -> list[(epoch, value)]
        self.fixed_steps = None  # optional list[int] of timesteps to render

    def _parse_key(self, key: str):
        # accept both 'timestep/...' and 'Episode/timestep/...'
        if key.startswith('Episode/'):  # strip Episode/ prefix if present
            key = key[len('Episode/'):]
        if not key.startswith(self.base_prefix):
            return None
        rest = key[len(self.base_prefix):]
        if '/t' in rest:
            label, tpart = rest.split('/t', 1)
        elif '_t' in rest:
            label, tpart = rest.split('_t', 1)
        else:
            return None
        # extract integer timestep and normalize key as t###
        try:
            step_n = int(''.join([c for c in tpart if c.isdigit()]))
        except ValueError:
            return None
        norm_step = f"t{step_n:03d}"
        return label, step_n, norm_step

    def accumulate_from_dict(self, epoch_num: int, log_dict: dict):
        for k, v in log_dict.items():
            parsed = self._parse_key(k)
            if parsed is None:
                continue
            label, step_n, _ = parsed
            val = float(v)
            if label not in self.store:
                self.store[label] = {}
            if step_n not in self.store[label]:
                self.store[label][step_n] = []
            self.store[label][step_n].append((int(epoch_num), val))


    def set_fixed_steps(self, steps):
        # steps: iterable of ints
        self.fixed_steps = sorted(list(set(int(s) for s in steps)))

    def build_charts(self) -> dict:
        charts = {}
        for label, step_map in self.store.items():
            all_epochs = sorted({e for series in step_map.values() for (e, _) in series})
            if len(all_epochs) == 0:
                continue
            # choose a fixed set of timesteps if provided; else use observed
            if self.fixed_steps is not None and len(self.fixed_steps) > 0:
                steps = self.fixed_steps
            else:
                steps = sorted(step_map.keys())

            ys = []
            keys = []
            for step_n in steps:
                series = step_map.get(step_n, [])
                d = {e: val for (e, val) in series}
                # default missing values to 0
                y = [d.get(e, 0.0) for e in all_epochs]
                ys.append(y)
                keys.append(f"t{step_n:03d}")

            table = wandb.Table(columns=["step", "lineVal", "lineKey"])
            for key, y_series in zip(keys, ys):
                for e, y in zip(all_epochs, y_series):
                    table.add_data(float(e), float(y), key)

            charts[f"Episode/timestep/{label}"] = wandb.plot_table(
                vega_spec_name="project_vit/colored_multilines_2",
                data_table=table,
                fields={"step": "step", "lineVal": "lineVal", "lineKey": "lineKey"},
                string_fields={
                    "title": f"{label} per demo timestep",
                    "xname": "epoch",
                    "yname": label if isinstance(label, str) else "value",
                    "legendTitle": "timestep",
                },
            )
        return charts

    def save_matplotlib(self, out_dir: str, epoch_num: int):
        charts_dir = os.path.join(out_dir, 'charts')
        os.makedirs(charts_dir, exist_ok=True)
        saved = 0
        for label, step_map in self.store.items():
            if not step_map:
                continue
            all_epochs = sorted({e for series in step_map.values() for (e, _) in series})
            if len(all_epochs) == 0:
                continue
            plt.figure(figsize=(8, 5))
            for step_id, series in sorted(step_map.items()):
                d = {e: val for (e, val) in series}
                y = [d.get(e, 0.0) for e in all_epochs]
                plt.plot(all_epochs, y, label=step_id)
            plt.title(f"{label} per demo timestep")
            plt.xlabel("epoch")
            plt.ylabel(label)
            plt.legend(ncol=2, fontsize=8)
            fname = os.path.join(charts_dir, f"timestep_{label}_epoch{int(epoch_num):05d}.png")
            plt.tight_layout()
            plt.savefig(fname)
            plt.close()
            saved += 1
        return saved


