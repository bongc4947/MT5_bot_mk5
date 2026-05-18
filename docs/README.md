# Documentation

Two libraries of documentation, for two kinds of reader.

## 📗 Guide — start here (plain English, no coding)

Read these in order. They explain the whole project with no jargon.

| # | Document | What it covers |
|---|---|---|
| 1 | [guide/01-what-is-this.md](guide/01-what-is-this.md) | What HYDRA mk5 is, in everyday language |
| 2 | [guide/02-how-it-works.md](guide/02-how-it-works.md) | How it makes decisions and stays safe |
| 3 | [guide/03-getting-started.md](guide/03-getting-started.md) | Step-by-step setup checklist |
| 4 | [guide/04-glossary.md](guide/04-glossary.md) | Plain definitions of every term used |

## 📘 Design — the technical library (for developers)

The full engineering record: why each decision was made and how each piece is
built. Fifteen documents, written as the project was designed.

| # | Document | Topic |
|---|---|---|
| 01 | [design/01_architecture_overview.md](design/01_architecture_overview.md) | What mk5 is and how it differs from mk4 |
| 02 | [design/02_headless_python_migration.md](design/02_headless_python_migration.md) | Replacing the MQL5 EA with pure Python |
| 03 | [design/03_intelligence_stack.md](design/03_intelligence_stack.md) | The six awareness layers |
| 04 | [design/04_data_plan.md](design/04_data_plan.md) | What data the model trains on |
| 05 | [design/05_model_design_TLOB.md](design/05_model_design_TLOB.md) | Order-book transformer design study |
| 06 | [design/06_patents_and_techniques.md](design/06_patents_and_techniques.md) | Patent-grade techniques surveyed |
| 07 | [design/07_reference_repos.md](design/07_reference_repos.md) | Open-source projects referenced |
| 08 | [design/08_research_sources.md](design/08_research_sources.md) | Bibliography |
| 09 | [design/09_build_order.md](design/09_build_order.md) | Recommended order of construction |
| 10 | [design/10_design_guidelines_and_proposals.md](design/10_design_guidelines_and_proposals.md) | 10 design principles + the two proposals |
| 11 | [design/11_proposal_B_execution_plan.md](design/11_proposal_B_execution_plan.md) | The chosen plan (Capital Efficiency) |
| 12 | [design/12_backtester_spec.md](design/12_backtester_spec.md) | The backtester specification |
| 13 | [design/13_emergency_runbook.md](design/13_emergency_runbook.md) | **Emergency procedures — 10 failure modes** |
| 14 | [design/14_prototype_status.md](design/14_prototype_status.md) | Honest status: done vs. not done |
| 15 | [design/15_cloud_training_and_hardware_tiers.md](design/15_cloud_training_and_hardware_tiers.md) | Cloud training, data sourcing, hardware tiers |

## Quick links

- **Something is wrong, stop now** → [design/13_emergency_runbook.md](design/13_emergency_runbook.md)
- **What actually works today** → [design/14_prototype_status.md](design/14_prototype_status.md)
- **Train a model in the cloud** → [../python/cloud/CELLS_TEMPLATE.md](../python/cloud/CELLS_TEMPLATE.md)
- **Connect & run** → [../launchers/README.md](../launchers/README.md)
