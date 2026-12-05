# Architecture

```mermaid
flowchart LR
    A["50 km synthetic rail loop"] --> B["Three WGS84 GPS fixes per capture"]
    A --> C["OpenCV proximity frame"]
    A --> D["Synthetic inspection record"]
    B --> E["GeoPandas to UTM, map match, average corrected fixes"]
    C --> F["OpenCV threshold, centroid, pixel-to-metre calibration"]
    E --> G["GPS chainage anchor"]
    E --> H["Position branch"]
    D --> H
    F --> I["Vision branch"]
    H --> J["PyTorch concatenate and regress signed residual"]
    I --> J
    G --> K["Add residual and wrap to loop"]
    J --> K
    K --> L["Held-out MAE and circular error"]
    A --> M["Ground-truth chainage"]
    M -->|Training segments only| J
    M -->|Held-out segments only| L
```
