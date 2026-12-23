// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

/**
 * @title FloodVerification
 * @notice Stores cryptographic fingerprints of flood-prediction records
 *         so that records can later be verified for tampering.
 */
contract FloodVerification {

    struct PredictionRecord {
        bytes32 dataHash;
        string recordId;
        uint8 floodPrediction;
        uint256 timestamp;
        address submittedBy;
    }

    mapping(bytes32 => PredictionRecord) private records;

    event PredictionRecorded(
        bytes32 indexed dataHash,
        string recordId,
        uint8 floodPrediction,
        uint256 timestamp,
        address indexed submittedBy
    );

    /**
     * @notice Store a flood prediction record on-chain.
     * @param dataHash SHA-256 hash of the prediction data, represented as bytes32.
     * @param recordId Unique identifier for the prediction record.
     * @param floodPrediction 0 = no flood, 1 = flood.
     */
    function recordPrediction(
        bytes32 dataHash,
        string calldata recordId,
        uint8 floodPrediction
    ) external {

        require(
            floodPrediction == 0 || floodPrediction == 1,
            "Prediction must be 0 or 1"
        );

        require(
            records[dataHash].timestamp == 0,
            "Record already exists"
        );

        records[dataHash] = PredictionRecord({
            dataHash: dataHash,
            recordId: recordId,
            floodPrediction: floodPrediction,
            timestamp: block.timestamp,
            submittedBy: msg.sender
        });

        emit PredictionRecorded(
            dataHash,
            recordId,
            floodPrediction,
            block.timestamp,
            msg.sender
        );
    }

    /**
     * @notice Check whether a hash has been registered.
     */
    function recordExists(
        bytes32 dataHash
    ) external view returns (bool) {

        return records[dataHash].timestamp != 0;
    }

    /**
     * @notice Retrieve a stored prediction record.
     */
    function getPrediction(
        bytes32 dataHash
    )
        external
        view
        returns (
            bytes32,
            string memory,
            uint8,
            uint256,
            address
        )
    {
        PredictionRecord memory record = records[dataHash];

        require(
            record.timestamp != 0,
            "Record not found"
        );

        return (
            record.dataHash,
            record.recordId,
            record.floodPrediction,
            record.timestamp,
            record.submittedBy
        );
    }

    /**
     * @notice Verify that a supplied hash corresponds to a stored record.
     */
    function verifyPrediction(
        bytes32 dataHash
    ) external view returns (bool) {

        return records[dataHash].timestamp != 0;
    }
}