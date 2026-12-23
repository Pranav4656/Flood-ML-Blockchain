import os
import json
import hashlib

from web3 import Web3


# ============================================================
# Configuration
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

VERIFICATION_PATH = os.path.join(
    BASE_DIR,
    "results",
    "blockchain_verification_result.json"
)


# ============================================================
# SHA-256 helper
# ============================================================

def sha256_text(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


# ============================================================
# Load saved original record
# ============================================================

if not os.path.exists(VERIFICATION_PATH):
    raise FileNotFoundError(
        "blockchain_verification_result.json was not found."
    )

with open(
    VERIFICATION_PATH,
    "r",
    encoding="utf-8"
) as file:
    saved_result = json.load(file)


original_record = {
    "record_id": saved_result["record_id"],
    "predicted_flood_event": saved_result["predicted_flood_event"],
    "predicted_probability": round(
        saved_result["predicted_probability"],
        10
    )
}

original_record_json = json.dumps(
    original_record,
    sort_keys=True,
    separators=(",", ":")
)

original_hash = sha256_text(
    original_record_json
)


# ============================================================
# Create tampered record
# ============================================================

tampered_record = original_record.copy()

# Deliberately modify one value.
# Original example: 0.007644886
# Tampered example: 0.907644886
tampered_record["predicted_probability"] = round(
    tampered_record["predicted_probability"] + 0.9,
    10
)

tampered_record_json = json.dumps(
    tampered_record,
    sort_keys=True,
    separators=(",", ":")
)

tampered_hash = sha256_text(
    tampered_record_json
)


# ============================================================
# Print comparison
# ============================================================

print("\n" + "=" * 60)
print("TAMPER DETECTION TEST")
print("=" * 60)

print("\nORIGINAL RECORD")
print(original_record_json)

print("\nORIGINAL SHA-256")
print(original_hash)

print("\nTAMPERED RECORD")
print(tampered_record_json)

print("\nTAMPERED SHA-256")
print(tampered_hash)

print("\nHash changed:", original_hash != tampered_hash)


# ============================================================
# Connect to blockchain
# ============================================================

print("\n" + "=" * 60)
print("CHECKING TAMPERED HASH AGAINST BLOCKCHAIN")
print("=" * 60)

if not os.path.exists(ABI_PATH):
    raise FileNotFoundError(
        f"Contract ABI not found:\n{ABI_PATH}"
    )

with open(
    ABI_PATH,
    "r",
    encoding="utf-8"
) as file:
    artifact = json.load(file)

web3 = Web3(
    Web3.HTTPProvider(RPC_URL)
)

if not web3.is_connected():
    raise ConnectionError(
        "Could not connect to Hardhat local blockchain."
    )

contract = web3.eth.contract(
    address=Web3.to_checksum_address(
        CONTRACT_ADDRESS
    ),
    abi=artifact["abi"]
)


# ============================================================
# Convert hashes to bytes32
# ============================================================

original_hash_bytes32 = bytes.fromhex(
    original_hash
)

tampered_hash_bytes32 = bytes.fromhex(
    tampered_hash
)


# ============================================================
# Blockchain checks
# ============================================================

original_exists = contract.functions.recordExists(
    original_hash_bytes32
).call()

tampered_exists = contract.functions.recordExists(
    tampered_hash_bytes32
).call()


print(
    "Original hash exists on blockchain:",
    original_exists
)

print(
    "Tampered hash exists on blockchain:",
    tampered_exists
)


# ============================================================
# Final verdict
# ============================================================

tamper_detected = (
    original_exists
    and not tampered_exists
    and original_hash != tampered_hash
)

print("\n" + "=" * 60)

if tamper_detected:
    print("TAMPER DETECTION STATUS: SUCCESS")
    print(
        "The modified prediction produces a different hash "
        "and does not match the blockchain record."
    )
else:
    print("TAMPER DETECTION STATUS: FAILED")


print("=" * 60)