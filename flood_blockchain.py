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
    "blockchain_verification_result.json"
)


# ============================================================
# SHA-256
# ============================================================

def sha256_text(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


# ============================================================
# CHECK FILES
# ============================================================

if not os.path.exists(ABI_PATH):
    raise FileNotFoundError(
        f"\nContract ABI not found:\n{ABI_PATH}\n\n"
        "Run 'npx hardhat compile' first."
    )

if not os.path.exists(PREDICTIONS_PATH):
    raise FileNotFoundError(
        f"\nPrediction file not found:\n{PREDICTIONS_PATH}\n\n"
        "Run final_xgboost_model.py first."
    )


# ============================================================
# LOAD CONTRACT ABI
# ============================================================

with open(
    ABI_PATH,
    "r",
    encoding="utf-8"
) as file:
    artifact = json.load(file)

ABI = artifact["abi"]


# ============================================================
# CONNECT TO LOCAL BLOCKCHAIN
# ============================================================

print("\n" + "=" * 60)
print("CONNECTING TO LOCAL BLOCKCHAIN")
print("=" * 60)

web3 = Web3(
    Web3.HTTPProvider(RPC_URL)
)

if not web3.is_connected():
    raise ConnectionError(
        "\nCould not connect to local blockchain.\n"
        "Make sure the other terminal is still running:\n"
        "npx hardhat node"
    )

print("Connected:", web3.is_connected())
print("Chain ID:", web3.eth.chain_id)


# ============================================================
# CONTRACT
# ============================================================

contract = web3.eth.contract(
    address=Web3.to_checksum_address(
        CONTRACT_ADDRESS
    ),
    abi=ABI
)


# ============================================================
# LOCAL ACCOUNT
# ============================================================

accounts = web3.eth.accounts
if not accounts:
    raise RuntimeError(
        "The local blockchain did not provide an unlocked account."
    )

account = accounts[0]

print("Sender account:", account)

balance = web3.eth.get_balance(
    account
)

print(
    "Account balance:",
    web3.from_wei(
        balance,
        "ether"
    ),
    "ETH"
)


# ============================================================
# LOAD FINAL MODEL PREDICTION
# ============================================================

predictions = pd.read_csv(
    PREDICTIONS_PATH
)

if predictions.empty:
    raise ValueError(
        "final_model_predictions.csv is empty."
    )

row = predictions.iloc[0]

actual_event = int(
    row["actual_flood_event"]
)

predicted_event = int(
    row["predicted_flood_event"]
)

predicted_probability = float(
    row["predicted_probability"]
)


# ============================================================
# CREATE UNIQUE RECORD ID
# ============================================================

record_id = "FLOOD-TEST-000001"


# ============================================================
# CREATE CANONICAL RECORD
# ============================================================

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


# ============================================================
# CREATE SHA-256 HASH
# ============================================================

data_hash_hex = sha256_text(
    canonical_record
)

data_hash_bytes32 = bytes.fromhex(
    data_hash_hex
)

if len(data_hash_bytes32) != 32:
    raise ValueError(
        "Generated SHA-256 hash is not 32 bytes."
    )


# ============================================================
# PRINT RECORD
# ============================================================

print("\n" + "=" * 60)
print("PREDICTION RECORD")
print("=" * 60)

print("Record ID:", record_id)

print(
    "Predicted flood:",
    predicted_event
)

print(
    "Predicted probability:",
    predicted_probability
)

print(
    "Actual test label:",
    actual_event
)

print("\nCanonical record:")
print(canonical_record)

print("\nSHA-256:")
print(data_hash_hex)


# ============================================================
# CHECK WHETHER HASH ALREADY EXISTS
# ============================================================

already_exists = contract.functions.recordExists(
    data_hash_bytes32
).call()


# ============================================================
# SUBMIT TO BLOCKCHAIN
# ============================================================

transaction_hash = None
block_number = None
gas_used = None

if already_exists:

    print("\nRecord already exists on blockchain.")

else:

    print("\nSubmitting prediction to blockchain...")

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

    print(
        "Transaction hash:",
        transaction_hash.hex()
    )

    receipt = web3.eth.wait_for_transaction_receipt(
        transaction_hash
    )

    block_number = receipt.blockNumber
    gas_used = receipt.gasUsed

    print(
        "Transaction confirmed."
    )

    print(
        "Block number:",
        block_number
    )

    print(
        "Gas used:",
        gas_used
    )


# ============================================================
# READ RECORD FROM BLOCKCHAIN
# ============================================================

stored_record = contract.functions.getPrediction(
    data_hash_bytes32
).call()

stored_hash = stored_record[0].hex()

stored_record_id = stored_record[1]

stored_prediction = int(
    stored_record[2]
)

stored_timestamp = int(
    stored_record[3]
)

stored_sender = stored_record[4]


# ============================================================
# VERIFY
# ============================================================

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


# ============================================================
# PRINT VERIFICATION
# ============================================================

print("\n" + "=" * 60)
print("BLOCKCHAIN VERIFICATION")
print("=" * 60)

print(
    "Stored hash:",
    stored_hash
)

print(
    "Hash matches:",
    hash_matches
)

print(
    "Record ID matches:",
    record_id_matches
)

print(
    "Prediction matches:",
    prediction_matches
)

print(
    "\nINTEGRITY STATUS:",
    "VALID"
    if verification_passed
    else
    "FAILED"
)


# ============================================================
# SAVE RESULT
# ============================================================

result = {
    "record_id": record_id,
    "predicted_flood_event": predicted_event,
    "predicted_probability": predicted_probability,
    "actual_test_label": actual_event,
    "canonical_record": canonical_record,
    "sha256_hash": data_hash_hex,
    "contract_address": CONTRACT_ADDRESS,
    "rpc_url": RPC_URL,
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
}

with open(
    OUTPUT_PATH,
    "w",
    encoding="utf-8"
) as file:
    json.dump(
        result,
        file,
        indent=2
    )


# ============================================================
# FINAL
# ============================================================

print("\nVerification result saved to:")
print(OUTPUT_PATH)

if not verification_passed:
    raise RuntimeError(
        "Blockchain integrity verification FAILED."
    )

print(
    "\nBlockchain integration test completed successfully."
)