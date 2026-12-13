"""Privacy controls for VehicleGPT: VIN pseudonymisation, encryption helpers, retention, forget.

Modules:
- keys: the 32-byte device key (mode 0600). Production would hold it in a TPM, HSM or TEE.
- pseudonym: HMAC-SHA256(device key, VIN) as the vehicle id; text scrubbing of VIN-shaped strings.
- db: opens the store, with SQLCipher when a key is supplied and sqlcipher3 is installed.
- crypto: AES-GCM for exported files (the cold tier does not exist yet; see policy).
- policy: the data-class table. retention: purge of raw driver data. forget: the CLI.
"""
