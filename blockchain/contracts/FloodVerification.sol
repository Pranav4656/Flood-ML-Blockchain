// SPDX-License-Identifier: MIT
pragma solidity ^0.8.28;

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

    function recordExists(
        bytes32 dataHash
    ) external view returns (bool) {
        return records[dataHash].timestamp != 0;
    }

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

    function verifyPrediction(
        bytes32 dataHash
    ) external view returns (bool) {
        return records[dataHash].timestamp != 0;
    }
}