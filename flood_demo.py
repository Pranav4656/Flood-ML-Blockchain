import os
import json
import hashlib
from datetime import datetime, timezone

import pandas as pd
import streamlit as st
from xgboost import XGBClassifier
from web3 import Web3


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(
    BASE_DIR,
    "results",
    "final_xgboost_model.json"
)

ABI_PATH = os.path.join(
    BASE_DIR,
    "blockchain",
    "artifacts",
    "contracts",
    "FloodVerification.sol",
    "FloodVerification.json"
)


# ============================================================
# BLOCKCHAIN CONFIGURATION
# ============================================================

RPC_URL = "http://127.0.0.1:8545"

CONTRACT_ADDRESS = (
    "0x5FbDB2315678afecb367f032d93F642f64180aa3"
)

FINAL_THRESHOLD = 0.10


# ============================================================
# STREAMLIT PAGE
# ============================================================

st.set_page_config(
    page_title="Flood Detection & Blockchain Verification",
    page_icon="🌊",
    layout="wide"
)

st.title(
    "🌊 Flood Detection & Blockchain Verification"
)

st.write(
    "Enter flood-risk conditions below. The final XGBoost "
    "model estimates flood probability. The prediction can "
    "then be recorded and integrity-verified on the local "
    "blockchain."
)


# ============================================================
# LOAD MODEL
# ============================================================

if not os.path.exists(MODEL_PATH):

    st.error(
        f"Final XGBoost model not found:\n{MODEL_PATH}"
    )

    st.stop()


@st.cache_resource
def load_model():

    model = XGBClassifier()

    model.load_model(
        MODEL_PATH
    )

    return model


model = load_model()
feature_columns = model.get_booster().feature_names

if not feature_columns:
    st.error("The saved model does not contain feature names.")
    st.stop()


# ============================================================
# FEATURE INPUTS
# ============================================================

st.subheader(
    "Model input features"
)

input_values = {}

land_cover_prefix = "land_cover_"
land_cover_features = [
    feature
    for feature in feature_columns
    if feature.startswith(land_cover_prefix)
]
numeric_features = [
    feature
    for feature in feature_columns
    if feature not in land_cover_features
]

st.caption(
    "Enter numerical values on the same standardized scale used to train the model."
)

if land_cover_features:
    land_cover_options = [
        feature[len(land_cover_prefix):]
        for feature in land_cover_features
    ]
    selected_land_cover = st.selectbox(
        "Land cover",
        options=land_cover_options
    )
    for feature in land_cover_features:
        input_values[feature] = float(
            feature == f"{land_cover_prefix}{selected_land_cover}"
        )

input_columns = st.columns(2)

for index, feature in enumerate(numeric_features):
    with input_columns[index % 2]:
        input_values[feature] = st.number_input(
            feature,
            min_value=-10.0,
            max_value=10.0,
            value=0.0,
            step=0.1,
            key=f"feature_{index}"
        )


input_df = pd.DataFrame(
    [input_values],
    columns=feature_columns
)


# ============================================================
# PREDICTION
# ============================================================

st.divider()

predict_button = st.button(
    "🔍 Predict Flood Risk",
    type="primary"
)


if predict_button:

    probability = float(
        model.predict_proba(
            input_df
        )[0, 1]
    )

    predicted_event = int(
        probability >= FINAL_THRESHOLD
    )

    st.session_state["probability"] = (
        probability
    )

    st.session_state["prediction"] = (
        predicted_event
    )


# ============================================================
# DISPLAY PREDICTION
# ============================================================

if "prediction" in st.session_state:

    probability = st.session_state[
        "probability"
    ]

    prediction = st.session_state[
        "prediction"
    ]

    st.subheader(
        "Model prediction"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        st.metric(
            "Flood probability",
            f"{probability * 100:.2f}%"
        )

    with col2:

        st.metric(
            "Decision threshold",
            f"{FINAL_THRESHOLD * 100:.2f}%"
        )

    with col3:

        if prediction == 1:

            st.error(
                "⚠️ FLOOD EVENT DETECTED"
            )

        else:

            st.success(
                "✅ NO FLOOD EVENT DETECTED"
            )


    # ========================================================
    # BLOCKCHAIN
    # ========================================================

    st.divider()

    st.subheader(
        "⛓️ Blockchain integrity verification"
    )

    blockchain_button = st.button(
        "Record Prediction on Blockchain"
    )


    if blockchain_button:

        # ----------------------------------------------------
        # ABI
        # ----------------------------------------------------

        if not os.path.exists(ABI_PATH):

            st.error(
                f"Contract ABI not found:\n{ABI_PATH}"
            )

            st.stop()


        # ----------------------------------------------------
        # CONNECT
        # ----------------------------------------------------

        web3 = Web3(
            Web3.HTTPProvider(
                RPC_URL
            )
        )

        if not web3.is_connected():

            st.error(
                "Could not connect to the local blockchain.\n\n"
                "Make sure the other terminal is running:\n"
                "npx hardhat node"
            )

            st.stop()


        # ----------------------------------------------------
        # LOAD ABI
        # ----------------------------------------------------

        with open(
            ABI_PATH,
            "r",
            encoding="utf-8"
        ) as file:

            artifact = json.load(
                file
            )


        # ----------------------------------------------------
        # CONTRACT INSTANCE
        # ----------------------------------------------------

        contract = web3.eth.contract(
            address=Web3.to_checksum_address(
                CONTRACT_ADDRESS
            ),
            abi=artifact["abi"]
        )


        # ----------------------------------------------------
        # ACCOUNT
        # ----------------------------------------------------

        accounts = web3.eth.accounts
        if not accounts:
            st.error(
                "The local blockchain did not provide an unlocked account."
            )
            st.stop()

        account = accounts[0]

        account_balance = web3.eth.get_balance(
            account
        )

        account_balance_eth = web3.from_wei(
            account_balance,
            "ether"
        )


        # ----------------------------------------------------
        # DEBUG / ACCOUNT STATUS
        # ----------------------------------------------------

        st.write(f"**Blockchain account:** `{account}`")

        st.write(
            f"**Account balance:** "
            f"`{account_balance_eth} ETH`"
        )

        if account_balance == 0:

            st.error(
                "The account has 0 ETH. "
                "Check that the local Hardhat node is running "
                "and its first account is funded."
            )

            st.stop()


        # ----------------------------------------------------
        # CREATE UNIQUE RECORD
        # ----------------------------------------------------

        now = datetime.now(
            timezone.utc
        )

        record_id = (
            "FLOOD-DEMO-"
            +
            now.strftime(
                "%Y%m%d%H%M%S%f"
            )
        )


        # ----------------------------------------------------
        # CANONICAL RECORD
        # ----------------------------------------------------

        record = {
            "record_id": record_id,
            "predicted_flood_event": prediction,
            "predicted_probability": round(
                probability,
                10
            ),
            "timestamp": now.isoformat()
        }


        canonical_record = json.dumps(
            record,
            sort_keys=True,
            separators=(",", ":")
        )


        # ----------------------------------------------------
        # SHA-256
        # ----------------------------------------------------

        data_hash_hex = hashlib.sha256(
            canonical_record.encode(
                "utf-8"
            )
        ).hexdigest()

        data_hash = bytes.fromhex(
            data_hash_hex
        )


        # ----------------------------------------------------
        # DISPLAY RECORD
        # ----------------------------------------------------

        st.write(
            f"**Record ID:** `{record_id}`"
        )

        st.write(
            "**Prediction record:**"
        )

        st.code(
            canonical_record,
            language="json"
        )

        st.write(
            f"**SHA-256:** `{data_hash_hex}`"
        )


        # ----------------------------------------------------
        # CHECK WHETHER HASH EXISTS
        # ----------------------------------------------------

        exists = contract.functions.recordExists(
            data_hash
        ).call()


        transaction_hash = None
        block_number = None
        gas_used = None


        # ----------------------------------------------------
        # SEND TRANSACTION
        # ----------------------------------------------------

        if not exists:

            nonce = web3.eth.get_transaction_count(
                account.address,
                "pending"
            )

            transaction = (
                contract
                .functions
                .recordPrediction(
                    data_hash,
                    record_id,
                    prediction
                )
                .build_transaction({
                    "from": account,
                    "nonce": nonce,
                    "gas": 300000,
                    "gasPrice": web3.to_wei(
                        1,
                        "gwei"
                    ),
                    "chainId": web3.eth.chain_id
                })
            )


            transaction_hash = web3.eth.send_transaction(
                transaction
            )


            receipt = (
                web3.eth
                .wait_for_transaction_receipt(
                    transaction_hash
                )
            )


            block_number = (
                receipt.blockNumber
            )

            gas_used = (
                receipt.gasUsed
            )

            st.success(
                "✅ Prediction recorded on blockchain."
            )

        else:

            st.info(
                "This exact prediction hash already "
                "exists on the blockchain."
            )


        # ----------------------------------------------------
        # READ FROM BLOCKCHAIN
        # ----------------------------------------------------

        stored = (
            contract
            .functions
            .getPrediction(
                data_hash
            )
            .call()
        )


        stored_hash = (
            stored[0].hex()
        )

        stored_record_id = (
            stored[1]
        )

        stored_prediction = int(
            stored[2]
        )

        stored_timestamp = int(
            stored[3]
        )

        stored_sender = (
            stored[4]
        )


        # ----------------------------------------------------
        # VERIFY
        # ----------------------------------------------------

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
            prediction
        )

        verified = (
            hash_matches
            and record_id_matches
            and prediction_matches
        )


        # ----------------------------------------------------
        # BLOCKCHAIN DETAILS
        # ----------------------------------------------------

        st.write(
            f"**Stored blockchain hash:** "
            f"`{stored_hash}`"
        )

        st.write(
            f"**Blockchain timestamp:** "
            f"`{stored_timestamp}`"
        )

        st.write(
            f"**Submitted by:** "
            f"`{stored_sender}`"
        )


        if transaction_hash:

            st.write(
                "**Transaction hash:**"
            )

            st.code(
                transaction_hash.hex()
            )

            st.write(
                f"**Block number:** "
                f"{block_number}"
            )

            st.write(
                f"**Gas used:** "
                f"{gas_used}"
            )


        # ----------------------------------------------------
        # FINAL VERIFICATION
        # ----------------------------------------------------

        st.subheader(
            "Integrity result"
        )

        if verified:

            st.success(
                "✅ INTEGRITY STATUS: VALID"
            )

        else:

            st.error(
                "❌ INTEGRITY STATUS: FAILED"
            )

        st.write(
            f"Hash matches: **{hash_matches}**"
        )

        st.write(
            f"Record ID matches: **{record_id_matches}**"
        )

        st.write(
            f"Prediction matches: **{prediction_matches}**"
        )