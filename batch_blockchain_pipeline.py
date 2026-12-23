import os
import json
import hashlib

import pandas as pd
from web3 import Web3


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RPC_URL = "http://127.0.0.1:8545"

CONTRACT_ADDRESS = "0x5FbDB2315678afecb367f032d93F642f64180aa3"

ABI_PATH = os.path.join(
    BASE_DIR,
    "blockchain",
    "artifacts",
    "contracts",
    "FloodVerification.sol",
    "FloodVerification.json"
)

PREDICTIONS_PATH = os.path.join(
    BASE_DIR,
    "results",
    "final_model_predictions.csv"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR,
    "results",
    "batch_blockchain_results.csv"
)

SUMMARY_PATH = os.path.join(
    BASE_DIR,
    "results",
    "batch_blockchain_summary.json"
)


# ============================================================
# SETTINGS
# ============================================================

# Number of predictions to send on-chain for the demonstration.
# This avoids creating thousands of local blockchain transactions.
BATCH_SIZE = 10


# ============================================================
# SHA-256
# ============================================================

def sha256_text(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


# ============================================================
# Check files
# ============================================================

if not os.path.exists(ABI_PATH):
    raise FileNotFoundError(
        f"Contract ABI not found:\n{ABI_PATH}\n"
        "Run 'npx hardhat compile' first."
    )

if not os.path.exists(PREDICTIONS_PATH):
    raise FileNotFoundError(
        f"Prediction file not found:\n{PREDICTIONS_PATH}\n"
        "Run final_xgboost_model.py first."
    )


# ============================================================
# Load ABI
# ============================================================

with open(
    ABI_PATH,
    "r",
    encoding="utf-8"
) as file:
    artifact = json.load(file)

ABI = artifact["abi"]


# ============================================================
# Load predictions
# ============================================================

predictions = pd.read_csv(
    PREDICTIONS_PATH
)

if predictions.empty:
    raise ValueError(
        "final_model_predictions.csv is empty."
    )

batch = predictions.head(BATCH_SIZE).copy()


# ============================================================
# Connect to blockchain
# ============================================================

print("\n" + "=" * 60)
print("CONNECTING TO LOCAL BLOCKCHAIN")
print("=" * 60)

web3 = Web3(
    Web3.HTTPProvider(RPC_URL)
)

if not web3.is_connected():
    raise ConnectionError(
        "Could not connect to Hardhat node.\n"
        "Make sure the other terminal is running:\n"
        "npx hardhat node"
    )

print("Connected:", web3.is_connected())
print("Chain ID:", web3.eth.chain_id)


contract = web3.eth.contract(
    address=Web3.to_checksum_address(
        CONTRACT_ADDRESS
    ),
    abi=ABI
)


accounts = web3.eth.accounts
if not accounts:
    raise RuntimeError(
        "The local blockchain did not provide an unlocked account."
    )

account = accounts[0]

print("Sender:", account)


# ============================================================
# Process batch
# ============================================================

results = []

successful_submissions = 0
successful_verifications = 0

print("\n" + "=" * 60)
print(f"PROCESSING BATCH OF {len(batch)} PREDICTIONS")
print("=" * 60)


for batch_index, (_, row) in enumerate(
    batch.iterrows(),
    start=1
):

    record_id = (
        f"FLOOD-BATCH-{batch_index:06d}"
    )

    predicted_event = int(
        row["predicted_flood_event"]
    )

    predicted_probability = float(
        row["predicted_probability"]
    )

    actual_event = int(
        row["actual_flood_event"]
    )

    # --------------------------------------------------------
    # Canonical record
    # --------------------------------------------------------

    record = {
        "record_id": record_id,
        "predicted_flood_event": predicted_event,
        "predicted_probability": round(
            predicted_probability,
            10
        )
    }

    canonical_record = json.dumps(
        record,
        sort_keys=True,
        separators=(",", ":")
    )

    # --------------------------------------------------------
    # SHA-256
    # --------------------------------------------------------

    data_hash_hex = sha256_text(
        canonical_record
    )

    data_hash_bytes32 = bytes.fromhex(
        data_hash_hex
    )

    # --------------------------------------------------------
    # Check existing record
    # --------------------------------------------------------

    exists = contract.functions.recordExists(
        data_hash_bytes32
    ).call()

    transaction_hash = None
    block_number = None
    gas_used = None

    # --------------------------------------------------------
    # Submit if necessary
    # --------------------------------------------------------

    if not exists:

        nonce = web3.eth.get_transaction_count(account)

        transaction = contract.functions.recordPrediction(
            data_hash_bytes32,
            record_id,
            predicted_event
        ).build_transaction({
            "from": account,
            "nonce": nonce,
            "gas": 300000,
            "gasPrice": web3.to_wei(
                1,
                "gwei"
            ),
            "chainId": web3.eth.chain_id
        })

        transaction_hash = web3.eth.send_transaction(
            transaction
        )

        receipt = web3.eth.wait_for_transaction_receipt(
            transaction_hash
        )

        block_number = receipt.blockNumber
        gas_used = receipt.gasUsed

        successful_submissions += 1

    # --------------------------------------------------------
    # Read from blockchain
    # --------------------------------------------------------

    stored = contract.functions.getPrediction(
        data_hash_bytes32
    ).call()

    stored_hash = stored[0].hex()

    stored_record_id = stored[1]

    stored_prediction = int(
        stored[2]
    )

    stored_timestamp = int(
        stored[3]
    )

    stored_sender = stored[4]

    # --------------------------------------------------------
    # Verify
    # --------------------------------------------------------

    hash_matches = (
        stored_hash.lower()
        ==
        data_hash_hex.lower()
    )

    record_id_matches = (
        stored_record_id
        ==
        record_id
    )

    prediction_matches = (
        stored_prediction
        ==
        predicted_event
    )

    verification_passed = (
        hash_matches
        and record_id_matches
        and prediction_matches
    )

    if verification_passed:
        successful_verifications += 1

    # --------------------------------------------------------
    # Print
    # --------------------------------------------------------

    print(
        f"\n[{batch_index}/{len(batch)}] "
        f"{record_id}"
    )

    print(
        f"Prediction: {predicted_event} | "
        f"Probability: {predicted_probability:.6f} | "
        f"Actual: {actual_event}"
    )

    print(
        f"Hash: {data_hash_hex}"
    )

    print(
        f"Blockchain verified: "
        f"{verification_passed}"
    )

    # --------------------------------------------------------
    # Store result
    # --------------------------------------------------------

    results.append({
        "record_id": record_id,
        "actual_flood_event": actual_event,
        "predicted_flood_event": predicted_event,
        "predicted_probability": predicted_probability,
        "sha256_hash": data_hash_hex,
        "transaction_hash": (
            transaction_hash.hex()
            if transaction_hash
            else None
        ),
        "block_number": block_number,
        "gas_used": gas_used,
        "stored_hash": stored_hash,
        "stored_record_id": stored_record_id,
        "stored_prediction": stored_prediction,
        "block_timestamp": stored_timestamp,
        "submitted_by": stored_sender,
        "hash_matches": hash_matches,
        "record_id_matches": record_id_matches,
        "prediction_matches": prediction_matches,
        "verification_passed": verification_passed
    })


# ============================================================
# Save batch results
# ============================================================

results_df = pd.DataFrame(
    results
)

results_df.to_csv(
    OUTPUT_PATH,
    index=False
)


# ============================================================
# Summary
# ============================================================

summary = {
    "batch_size": len(batch),
    "successful_submissions": successful_submissions,
    "successful_verifications": successful_verifications,
    "all_verified": (
        successful_verifications
        ==
        len(batch)
    ),
    "contract_address": CONTRACT_ADDRESS,
    "rpc_url": RPC_URL,
    "chain_id": web3.eth.chain_id
}

with open(
    SUMMARY_PATH,
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        summary,
        file,
        indent=2
    )


# ============================================================
# Final output
# ============================================================

print("\n" + "=" * 60)
print("BATCH BLOCKCHAIN PIPELINE COMPLETED")
print("=" * 60)

print(
    f"Batch size: {len(batch)}"
)

print(
    f"Submitted: {successful_submissions}"
)

print(
    f"Verified: {successful_verifications}"
)

print(
    "All verified:",
    summary["all_verified"]
)

print("\nSaved:")
print(OUTPUT_PATH)
print(SUMMARY_PATH)