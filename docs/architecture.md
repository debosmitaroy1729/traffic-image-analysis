# VEGA+ — Traffic Violation Detection: System Architecture

> Refined four-stage agentic pipeline with edge-case handling.
> Design contract: **VLM reasons; specialists detect & measure. Abstain, never guess —
> maximize recall into REVIEW, maximize precision into AUTO-ISSUE.**

---

## 1. Full pipeline (Mermaid)

```mermaid
flowchart TD
    %% ============ INPUTS ============
    IN["📷 Input<br/>traffic image(s)<br/>single frame OR 2-3 burst<br/>+ camera_id, timestamp, GPS"]

    %% ============ SIDE STORE ============
    subgraph CTX["🗂️ CAMERA CONTEXT STORE (per camera_id)"]
        direction TB
        CTX1["stop-line polygon"]
        CTX2["lane-direction vectors"]
        CTX3["signal-light ROI"]
        CTX4["no-parking zones + schedule"]
        CTX5["homography H (px → metric)"]
        CTX6["exemption / VIP list"]
    end

    %% ============ STAGE 0 ============
    subgraph S0["STAGE 0 — INPUT GATE"]
        direction TB
        G1["integrity check<br/>(corrupt / truncated)"]
        G2["dedup (perceptual hash)"]
        G3["empty-scene / no-actor reject"]
        G4["attach camera_id → load context"]
        G1 --> G2 --> G3 --> G4
    end

    %% ============ STAGE 1 ============
    subgraph S1["STAGE 1 — SCENE CLASSIFIER (updatable)"]
        direction TB
        C1["Gemma-3 27B (primary)"]
        C2["Llama-3.2 11B-V (fallback)"]
        C3["OpenCV heuristic (fallback)"]
        C1 -. fail .-> C2 -. fail .-> C3
        COUT["class c ∈ {CLEAN, CONGESTED,<br/>HAZY, NIGHT, GLARE, RAIN}"]
    end

    %% ============ STAGE 2 ============
    subgraph S2["STAGE 2 — ADAPTIVE ROUTER (preprocessing)"]
        direction TB
        R0["CLEAN → identity"]
        R1["CONGESTED → pyramid tiler [2×2,3×3] → VLM tile filter"]
        R2["HAZY → Fourier+DCP dehaze → tiler → filter"]
        R3["NIGHT → low-light enhance (Zero-DCE / Retinex)"]
        R4["GLARE → highlight recovery / deglare"]
        R5["RAIN/BLUR → derain / deblur"]
        RR["enhanced set R = {(Iᵢ, bᵢ, sᵢ)}"]
        R0 --> RR
        R1 --> RR
        R2 --> RR
        R3 --> RR
        R4 --> RR
        R5 --> RR
    end

    %% ============ STAGE 2.5 ============
    subgraph S25["STAGE 2.5 — HYBRID DETECTION LAYER (recall net)"]
        direction TB
        D1["vehicle detector"]
        D2["person / rider detector"]
        D3["plate detector"]
        D4["helmet detector"]
        D5["seatbelt detector"]
        D6["pose / keypoint estimator<br/>(count · on-head · in-vehicle)"]
        D7["SAM-3 — segment ALL proposals"]
        D8["multi-object tracker (if burst)"]
        AG["🔗 ACTOR GRAPH<br/>vehicle ↔ rider(s) ↔ plate<br/>spatially linked"]
        D1 --> AG
        D2 --> AG
        D3 --> AG
        D4 --> AG
        D5 --> AG
        D6 --> AG
        D7 --> AG
        D8 --> AG
    end

    %% ============ STAGE 3 ============
    subgraph S3["STAGE 3 — MASTER AGENT (ReAct loop, reasons over ACTOR GRAPH)"]
        direction TB
        L1["Thought τₜ"]
        L2["Action aₜ"]
        L3["Observation oₜ"]
        L1 --> L2 --> L3 --> L1
        TOOLS["TOOLS: SAM-3 · RAG-rules · Region Cropper<br/>+ GEOMETRIC RULE ENGINE · + Scene-Model query"]
        L2 -.-> TOOLS -.-> L3
        FIN["finalize() → V = {vᵢ}<br/>each tagged FRAME | GEOMETRY | SEQUENCE"]
        L1 --> FIN
    end

    %% ============ STAGE 3.5 ============
    subgraph S35["STAGE 3.5 — EVIDENCE FUSION + PLATE LINK"]
        direction TB
        F1["calibrated_conf = fuse(VLM, detector, geometry)"]
        F2["associate plate → violating actor<br/>(IoU / containment)"]
        F3["dedicated OCR (NOT the VLM)"]
        F1 --> F2 --> F3
    end

    %% ============ STAGE 4 ============
    subgraph S4["STAGE 4 — INDEPENDENT VERIFIER (uncorrelated)"]
        direction TB
        V1["GEOMETRY → deterministic recheck vs scene model"]
        V2["APPEARANCE → cross-model / detector agreement"]
        V3{"consistent?"}
        V1 --> V3
        V2 --> V3
    end

    %% ============ STAGE 5 ============
    subgraph S5["STAGE 5 — DECISION ROUTER"]
        direction TB
        E0["exemption filter"]
        E1["AUTO-ISSUE<br/>(high conf + geom-verified)"]
        E2["HUMAN-REVIEW<br/>(low conf / disagreement)"]
        E3["CANDIDATE-DEFER<br/>(SEQUENCE type, single frame)"]
        E4["DISCARD<br/>(no actor / exempt)"]
        E0 --> E1
        E0 --> E2
        E0 --> E3
        E0 --> E4
    end

    %% ============ OUTPUTS / PERSISTENCE ============
    OUT["📦 EVIDENCE PACKAGE<br/>annotated image Î · metadata<br/>plate · risk level · calibrated conf · route"]
    DB[("Violation DB")]
    AN["📊 Analytics & Reporting<br/>stats · trends · search · summaries"]
    HR["🧑‍⚖️ Human Review UI"]
    HN[("Hard-negative store")]
    AL["♻️ Active learning → retrain detectors"]
    EV["📈 Evaluation<br/>Acc · Precision · Recall · F1 · mAP<br/>latency · throughput · scalability"]

    %% ============ FLOW ============
    IN --> S0 --> S1
    COUT --> S2
    C1 --> COUT
    RR --> S25
    AG --> S3
    FIN --> S35
    F3 --> S4
    V3 -- "inconsistent (max N=3)" --> S3
    V3 -- consistent --> S5
    E1 --> OUT
    E2 --> OUT
    E3 --> OUT
    OUT --> DB --> AN
    E2 --> HR --> HN --> AL --> S25
    OUT --> EV

    %% ============ CONTEXT WIRING ============
    CTX -. queried .-> S0
    CTX -. queried .-> S3
    CTX -. queried .-> S4
    CTX -. queried .-> S5

    %% ============ STYLES ============
    classDef store fill:#fff3cd,stroke:#d39e00,color:#000
    classDef newc fill:#d4edda,stroke:#28a745,color:#000
    class CTX,CTX1,CTX2,CTX3,CTX4,CTX5,CTX6 store
    class S25,S35,S5 newc
```

---

## 2. Data artifacts that flow between stages

| Edge | Artifact | Shape / fields |
|---|---|---|
| 0 → 1 | validated image | `image, camera_id, ts, gps, context_ref` |
| 1 → 2 | scene class | `c ∈ {CLEAN,CONGESTED,HAZY,NIGHT,GLARE,RAIN}` |
| 2 → 2.5 | enhanced set `R` | `{(Iᵢ, bbox bᵢ, score sᵢ)}` |
| 2.5 → 3 | **actor graph** | nodes: `{vehicle, rider, plate}` ; edges: `belongs_to`, `rides`, `wears` ; each node has `mask, bbox, det_conf, pose` |
| 3 → 3.5 | candidate violations `V` | `{type, actor_ref, evidence_box, vlm_conf, decidability ∈ {FRAME,GEOMETRY,SEQUENCE}}` |
| 3.5 → 4 | enriched `V` | `+ plate_text, plate_conf, geo_conf, fused_conf` |
| 4 → 5 | verified `V` | `+ verifier_verdict, agreement_score` |
| 5 → out | routed `V` | `+ route ∈ {AUTO_ISSUE, REVIEW, DEFER, DISCARD}` |

---

## 3. Per-violation decidability matrix

| Violation | Decidability | Primary evidence | If evidence absent |
|---|---|---|---|
| Helmet non-compliance | FRAME | helmet detector + pose (on-head) | REVIEW |
| Seatbelt non-compliance | FRAME | seatbelt detector + deglare | REVIEW |
| Triple riding | FRAME | pose/keypoint count on 2-wheeler | REVIEW |
| Illegal parking | GEOMETRY | no-park zone ∩ vehicle box + schedule | DEFER |
| Stop-line violation | GEOMETRY | stop-line polygon vs vehicle box | DEFER |
| Wrong-side driving | GEOMETRY (+SEQUENCE) | heading vs lane vector | DEFER |
| Red-light violation | SEQUENCE | signal ROI state + motion across line | DEFER (single frame) |

---

## 4. Failure-handling rules (architectural invariants)

1. **Abstain, don't guess.** Every module may emit `UNCERTAIN`, which always routes to HUMAN-REVIEW.
2. **VLM reasons; specialists detect & measure.** Counting, localization, OCR, geometry → deterministic/specialized modules.
3. **Recall via OR, precision via AND.** Detector ∪ VLM proposals for recall; agent + geometry confirmation for precision.
4. **Uncorrelated verification.** Stage 4 must not be a second pass of the Stage 3 VLM.
5. **Missed ≠ wrong.** A missed call becomes a DEFER/REVIEW, never a wrong AUTO-ISSUE.
