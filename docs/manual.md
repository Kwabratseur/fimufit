# fimufit user manual

## Quick start

1. Start the app and open the home page.
2. Choose **Try it with example data** for the basic heated-room workflow, or **Try multi-case example** for the synthetic sun/blinds lab.
3. Follow the six steps in the left rail: **Data → Model → Test → Fit → Results → Predict**.
4. Use **New here? Follow a guided path** on the home page for the collapsible checklist. Expandable tips are available on the individual pages.

Projects are saved in `~/fimufit` by default. If the UI looks older than the code, hard-refresh the browser page.

## The synthetic sun/blinds lab

**Try multi-case example** creates a generated CSV with outdoor temperature, solar radiation, heater power, blind state, and a simulated room temperature.

- `Blind = 0` means **open**.
- `Blind = 1` means **closed**.
- Open and closed periods alternate between morning and afternoon, producing different solar responses.
- The known ground-truth values are `U = 0.8` and `G = 0.65`.

The project contains three cases:

1. **Night · blinds closed** — filters `Psol = 0` and `Blind = 1`; fit glass **U**.
2. **Day · blinds open** — filters `Psol > 50` and `Blind = 0`; fit solar **G**.
3. **Day · blinds closed** — filters `Psol > 50` and `Blind = 1`; fit solar **G**.

Fit C1 first. C2 and C3 reuse C1's `U` and `C` through `&C1_U` and `&C1_C`, then fit their own `G`. The Model page shows the cases as one integrated SVG: arrows connect the models and labels identify inherited and case-qualified parameters. The editable equation panels remain below the diagram.

## Predict: choose the result

Open **Predict** and use **Model / result**:

- **All cases · combined** — the default for projects with multiple cases. Each case runs with its own model, parameters, filters, and input sources. Matching rows are merged into one result, with a dark combined line and a distinct color for each case's model part. Intermediate outputs can be enabled from the chart legend.
- **Project model** — runs the project-level model, not a combination of the cases.
- **C1, C2, …** — runs one individual case model.

Combined Predict merges rows in case order. If filters overlap, the first matching case in case order wins. Rows outside every case filter remain blank; the page reports covered, uncovered, and overlapping rows instead of silently assigning them to a model.

## Data scopes

The **Data scope** selector makes the dataset unambiguous:

| Scope | Rows used | Typical use |
|---|---|---|
| **Case-filtered data** | Project filters plus the selected case's filters | Predict only the rows used for that case |
| **Project-filtered data** | Project filters only; case filters do not restrict the run | Run a case model on the broader project dataset |
| **Original merged data** | Every merged row, including rows removed by project and case filters | Run a model on the original whole dataset |

For an individual case, choose **Original merged data** and **Whole selected data** to run that case's model on the original whole dataset rather than only its filtered training rows.

**Period** and the per-input source menus refer to the selected scope. Labels such as **Selected data · whole**, **Selected data · trained**, and **Selected data · test** therefore do not implicitly mean the original dataset. **Original merged data** is the explicit choice when you mean every merged row.

For each model input you can choose a dataset period within that scope or **Generate profile…**. Period-limited inputs are strict: only the actual overlap of the requested output period and all selected input coverage is simulated. Disjoint periods produce an error instead of filling values from another period; generated profiles are not extrapolated.

## Fit and results

- Fit cases in dependency order, or use **Run all cases** with chronological or parallel dependency-aware execution.
- Case simulation and fitting preserve the full time grid. Case filters mask the fitting score and visible output rows, so excluded periods do not create artificial state jumps.
- Sensitivity sweeps use the same case mask.
- **Results** combines case simulations, parameters, measured data, and intermediate outputs in one interactive chart. Click legend entries to show or hide traces.

## Export and rerun without the UI

Choose **Export project (.zip)**. The archive contains the project, uploaded/generated files, merged data, case models, parameters, and `run_with_python.py`.

```bash
unzip project.fimufit.zip -d project
cd project
python run_with_python.py
```

The script reruns cases in dependency order and writes per-case CSV files under `results/`. Case simulation uses the same full-grid masked approach as the UI.

## API examples

Create the synthetic multi-case project:

```bash
curl -X POST http://localhost:8765/api/projects \
  -H 'Content-Type: application/json' \
  -d '{"name":"Sun and blinds","example":true,"multi_case":true}'
```

Run one case on the original merged dataset:

```bash
curl -X POST http://localhost:8765/api/projects/PROJECT_ID/simulate \
  -H 'Content-Type: application/json' \
  -d '{"case":"CASE_ID","mode":"free","part":"all","data_scope":"original"}'
```

Run the combined multi-case prediction:

```bash
curl -X POST http://localhost:8765/api/projects/PROJECT_ID/simulate \
  -H 'Content-Type: application/json' \
  -d '{"multi_case":true,"mode":"free","part":"all","data_scope":"original"}'
```

The combined response includes the merged chart, per-case simulations, parameters, strict-input status, and coverage metadata.
