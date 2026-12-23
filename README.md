<div align="center">

# 🌊 FloodSignal

### Predict · Anchor · Verify

An interactive flood-classification demo that pairs an XGBoost model with tamper-evident prediction receipts on a local blockchain.

[Launch the demo](#quick-start) · [Explore the workflow](#the-predict--anchor--verify-loop) · [See the project map](#project-map)

</div>

> [!IMPORTANT]
> **Research/demo only.** This project is not a real-time flood-warning system. Do not use its predictions for emergency response or real-world safety decisions.

## What makes FloodSignal different?

FloodSignal gives a model prediction a traceable integrity receipt:

- **Explore flood classification** with baseline, calibrated, cost-sensitive, and ensemble experiments.
- **Inspect a prediction** in an interactive Streamlit interface.
- **Anchor a receipt** with SHA-256 and the `FloodVerification` Solidity contract.
- **Verify integrity** by comparing the receipt with the record stored on a local Hardhat chain.

## The predict · anchor · verify loop

```mermaid
flowchart LR
    A[Model inputs] --> B[XGBoost model]
    B --> C[Probability and decision]
    C --> D[Prediction receipt]
    D --> E[SHA-256 digest]
    E --> F[FloodVerification contract]
    F --> G[Verify the receipt]
```

Only the receipt digest and selected metadata are submitted on-chain. Input values are not written to the contract. This demonstrates integrity checking; it does not prove that a prediction is correct or make a record private.

<details>
<summary><strong>Open the six-step demo flow</strong></summary>

1. Choose model inputs in the Streamlit interface.
2. Calculate a flood-event probability with the saved XGBoost model.
3. Compare it with the demo decision threshold.
4. Create a prediction receipt and hash it with SHA-256.
5. Submit the digest and receipt fields to `FloodVerification`.
6. Retrieve the anchored record and check its integrity reference.

</details>

## Quick start

### Prerequisites

- Python 3
- Node.js and npm (compatible with Hardhat 3)
- PowerShell on Windows, or a terminal on macOS/Linux

### 1. Install Python dependencies

From the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS/Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### 2. Start the local blockchain

In **Terminal 1**:

```bash
cd blockchain
npm install
npx hardhat node
```

Leave the node running. The demo uses an unlocked account supplied by this local node; it does not need a private key in the project.

### 3. Compile and deploy the contract

In **Terminal 2**, from the repository root:

```bash
cd blockchain
npx hardhat compile
npx hardhat ignition deploy ignition/modules/FloodVerification.ts --network localhost
```

### 4. Launch the interactive app

In **Terminal 3**, from the repository root:

```bash
python -m streamlit run flood_demo.py
```

Open [http://localhost:8501](http://localhost:8501). The demo loads the included model from `results/final_xgboost_model.json`. Enter numerical values on the model's standardized scale, choose a land-cover category, then use **Record Prediction on Blockchain** to anchor and inspect a receipt.

## Project map

| Path | Purpose |
|---|---|
| `flood_demo.py` | Streamlit prediction and blockchain-integrity demo |
| `final_xgboost_model.py` | Final model training and evaluation |
| `calibrated_xgboost.py`, `cost_sensitive_xgboost.py`, `stacked_ensemble.py` | Model variants and comparisons |
| `threshold_analysis.py`, `model_diagnostics.py`, `error_analysis.py` | Threshold and model diagnostics |
| `flood_blockchain.py`, `batch_blockchain_pipeline.py`, `tamper_test.py` | Blockchain recording and verification experiments |
| `contracts/FloodVerification.sol` | Prediction-integrity contract |
| `blockchain/` | Hardhat configuration and deployment module |
| `results/final_xgboost_model.json` | Saved model used by the demo |
| `requirements.txt` | Python dependencies |
