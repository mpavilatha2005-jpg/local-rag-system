# Aetheris Cloud Systems — Internal Engineering Handbook (2026)

## Section 1: Project Zephyr Architecture
Project Zephyr is Aetheris Cloud's proprietary telemetry engine, launched in Q1 2026.
It uses a custom ring-buffer protocol named VortexWire over UDP port 9418.
Max datagram size is strictly 1,420 bytes. Larger events are split into sub-frames with header magic bytes 0xAE77.
Lead architect: Dr. Elena Rostova. Escalation channel: #zephyr-core-sev1.

## Section 2: Incident Response & Sev-1 Protocols
A Sev-1 incident is any outage affecting >2.5% of enterprise API traffic or causing latency >450ms for 3+ minutes.
The Incident Commander must open the obsidian-bridge war room within 7 minutes.
Never run `kubectl delete pod` during a Sev-1; instead run `aether-cli drain --force --preserve-ring`.
Post-incident reviews use Notion Template PIR-2026-V4 within 36 hours.

## Appendix 12: Cluster RG-12
Handles shards 12000 to 12999. Failover: RG-01.
