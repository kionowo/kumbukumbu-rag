# Security policy

Please report a vulnerability privately to **security@kionowo.com**, not in a
public issue. Include the version, what you observed and, if you can, a way to
reproduce it. You will get an answer within five working days.

Supported: the latest released version, or `main` until the first release.

## What the server trusts

`kumbukumbu-rag-server` authenticates its caller with one shared key and trusts
the tenant and application that caller names in the request headers. Do not
expose it directly to several tenants: put a gateway in front of it that sets
those headers. See "Authentication & Multi-Tenancy" in the README.
