# RFC 3161 test fixture

`sigstage-hello-sha256.tsr` and `sigstage-ts_chain.pem` are copied unchanged from the
test fixtures of [rfc3161-client](https://github.com/trailofbits/rfc3161-client) 1.0.9
(`test/fixtures/sigstage/`, Apache License 2.0). The response is a real RFC 3161
timestamp from the timestamp.sigstage.dev TSA over the 5-byte message `hello`, made
in May 2025. Mist uses it only to test that `veil.anchor.verify_timestamp` accepts a
genuine token and rejects a wrong message. It says nothing about any Mist registry.
