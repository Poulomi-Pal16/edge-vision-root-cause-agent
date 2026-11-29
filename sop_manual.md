# Standard Operating Procedure (SOP) — Surface Inspection Line Adjustments

This manual defines the approved corrective actions for surface inspection defect categories detected on the production line.

## Baseline Operating Rules

| Defect Category | Trigger Condition | Approved Operator Action |
| --- | --- | --- |
| Scratches | `max_defect_length_px > 40` | Reduce `line_speed_mpm` by 15% and inspect guide rollers for debris. |
| Pinholes | `defect_count > 3` per frame | Lower `roller_temp_c` by 5°C and check compound moisture logs. |
| Edge Tears | Any occurrence (`count >= 1`) | Halt line immediately, recalibrate edge-trim tension, and quarantine the batch. |

## Detailed Defect Protocols

### Scratches
- **Defect Key:** `scratches`
- **Trigger Condition:** `max_defect_length_px > 40`
- **Approved Operator Action:** Reduce `line_speed_mpm` by 15% and inspect guide rollers for debris.

### Pinholes
- **Defect Key:** `pinholes`
- **Trigger Condition:** `defect_count > 3` per frame
- **Approved Operator Action:** Lower `roller_temp_c` by 5°C and check compound moisture logs.

### Edge Tears
- **Defect Key:** `edge_tears`
- **Trigger Condition:** Any occurrence (`count >= 1`)
- **Approved Operator Action:** Halt line immediately, recalibrate edge-trim tension, and quarantine the batch.
