# Design

## D1. Standard library server, no framework

`http.server.ThreadingHTTPServer` with one `BaseHTTPRequestHandler` subclass built by `make_handler`. No new dependency, so no dependency red-team round. Threads keep the static files and `/api/info` responsive while a slow explanation runs; one `threading.Lock` inside `ModelService` serialises every model call, because neither Ultralytics nor the torch model is safe for concurrent use.

## D2. Uploads are raw bodies, not multipart

The page sends the image file as the request body with its own `Content-Type` (`image/jpeg` or `image/png`). This avoids a multipart parser. It also means a cross-site page cannot send the request without a CORS preflight (those content types are not "simple"), and the server never answers a preflight, so a foreign website cannot make the local GPU work. The server checks `Content-Length` before reading the body.

## D3. Local only by default, Host header checked

Default bind is `127.0.0.1`. Every request must carry a `Host` header whose name (without port) is `127.0.0.1`, `localhost` or the bind host, which blocks DNS rebinding. Binding to another address logs a warning that the app has no authentication.

## D4. Samples by number, never by path

The page picks a test image by integer id from a list built at start-up from the dataset YAML (2 per species, seeded). No request path is joined to a file path. Static files come from a fixed dictionary.

## D5. Boxes are drawn in the browser

`/api/predict` returns box coordinates in source pixels; `app.js` draws them on a canvas, so the slider for the confidence threshold works without new requests. The response lists every detection with confidence at least `LIST_CONF_FLOOR` (0.05); the image-level species uses the project's threshold (0.25, `detections.image_prediction`).

## D6. Explanations on request

Occlusion for the top detection takes several seconds on the GPU (hundreds of forward passes), so it runs only when the user presses "Explain". Overlays are PNG data URLs, scaled to at most 1024 px on the long side.

## D7. Output safety

JSON responses only from `json.dumps`. `app.js` writes text with `textContent`, never `innerHTML`. Every response carries a strict Content-Security-Policy (`default-src 'self'`, no inline scripts), `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Cache-Control: no-store`. Error bodies are generic; details go to the log.

## Questions

(none)

## Decisions recorded by the leader (2026-12-19, from tester-webapp's assumptions)

- A1. `explain` with no detection but a classifier: `target` and `occlusion_png` are null, `gradcam_png` is still returned.
- A2. `run_cli` calls `server_close()` and logs `http://host:port/` at INFO on `parasite_eggs.webapp`; a `GpuUnavailableError` message goes to the error log.
- A3. Only `len(body) > MAX_UPLOAD_BYTES` is 413; a header above `MAX_IMAGE_PIXELS` is 413 without decoding; a Pillow decompression-bomb error is 400 or 413, never 500.
- A4. Empty and missing `Host` are both 403; bracketed IPv6 hosts are parsed. PUT, DELETE and PATCH on known paths give 405; HEAD is not specified.
- A5. Limits (`MAX_UPLOAD_BYTES`, `MAX_IMAGE_PIXELS`, `MAX_OVERLAY_SIDE`) are read from the module at call time, not bound as default arguments.
