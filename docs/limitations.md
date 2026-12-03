# Limitations and what is not verified

Back to the [README](../README.md).

> Written on 21 November 2026, before the first full recordings of a real room. The runs with a real phone and a real room on 21-23 November (32 recognition attempts, the door after restarts, after a change of light and after loss of tracking) are reported in the app repository: [assignment report](https://github.com/BRANDAY/markerless-ar-vr-portal/blob/main/docs/reports/professor-report.pdf) and [methods comparison](https://github.com/BRANDAY/markerless-ar-vr-portal/blob/main/docs/reports/methods-comparison.pdf). The points below that say "not verified with a real phone" are older than those runs.

## Limitations and what is not verified

* **No full recording of a real room has been processed.** From a phone
  (Xiaomi 14 Ultra) the server has read two accidental captures of about one
  second (15 and 18 frames). They settled the file format - frames stored
  landscape with a 90-degree rotation tag, poses of the upright picture, one
  pose line per frame at a variable frame rate, quaternion order, mesh layout -
  and `tests/test_device_capture.py` checks the reader against them (the tests
  are skipped where those files are not present; they are not in the
  repository). They are far too short for a map, and the server now refuses
  such a recording at upload with the reason. Everything about map quality,
  room plan and doorway in a real room is therefore still unknown, as are: a
  recording of one to two minutes (size, upload time, build time), a phone held
  in landscape, an encoder that drops frames, and the uploaded mesh together
  with a recording.
* **A build can still produce a poor map.** Structure from motion is not
  deterministic; on a hard stretch of the test sequence one build put half of
  the cameras 0.3-3 m away from their recorded positions and localisation
  against it was wrong by 8 degrees and 26 cm. The builder now repeats the
  reconstruction when fewer than 60 % of the cameras agree with the recording,
  leaves out single images that are far off, and reports a poor or thin map as
  a warning (job result and panel). The limits of the rule are tested
  (`tests/test_mapping_warnings.py`); every build since then came out good, so
  the warning itself has not been seen again.
* **The room plan of a short scan is not repeatable.** Three builds of the same
  10 s test clip gave the same map and three times the same localisation, but
  two walls, a corner and a door candidate once and no wall twice: both walls
  are seen over only 0.8-1.1 m of their height, right at the 1.2 m the plan
  asks of a wall (the rule that keeps furniture out). The server now says so
  in the plan's `reason`, in the job warnings and in the panel, with what to do
  ("tilt the phone up and down so that the walls are seen from the floor to
  the ceiling"). Whether a real scan with a phone held upright - which sees
  far more of a wall's height than this 640 x 480 clip - has the same
  weakness is not known.
* **Whether `onCameraTransformUpdate` delivers degrees** was verified in source
  only for `getCameraOrientationAsync`; sending `forward` + `up` avoids the
  question.
* **A map built from a plain video can be silently wrong.** On the test
  sequence pure SfM produced a model with a fine reprojection error in which
  five images were 25 m off and a stretch of the walk was shifted by up to
  0.65 m; localisation against it returned confident but wrong poses (see
  "Measured numbers"). The jump filter removes the gross cases, but drift can
  only be prevented when the capture carries metric poses (AR recording),
  which is the unverified input kind. For a plain video: walk slowly, close the
  loop, and look at `points.ply` / the camera path before trusting the map.
* **Lighting, moved furniture, people** were only approximated by synthetic
  image perturbations. Real evening/daylight differences change shadows and
  reflections, which a brightness curve does not model.
* **Scale of a plain-video map** comes from ARCore at run time and inherits its
  error; a metric map from an AR recording avoids that but its reader is the
  unverified part above.
* **Accuracy needs parallax.** Far-away, low-texture or repetitive views
  (blank walls, ceilings, identical cabinet doors) give weak or failed results;
  the verdict thresholds are tuned on one public sequence only.
* **The room plan has never seen a real phone recording.** It is verified on
  synthetic rooms and, for the walls only, on one public sequence. Known weak
  points: walls hidden behind furniture are not found or are found at the
  furniture; white walls give the map few 3D points, which is exactly where the
  depth has to be extrapolated; glass doors, mirrors and floor-length windows
  confuse both depth and detector; the detector's idea of a "door" includes
  cupboard doors and wooden panels (the size and floor checks remove most, not
  all). A wrong doorway is possible - the app should let the user reject it
  (`PUT /maps/{id}/portal`, or the manual anchor).
* **Rooms are assumed to have a flat floor and vertical walls**; one room per
  map; no curved walls, no stairs, no sloped ceilings.
* **One room, one server.** Retrieval is a VLAD index held in memory; fine for
  a few hundred map images, not for a building. One localisation runs at a time
  (4 GB VRAM); requests queue.
* **The two modes were run with simulated phones only.** Staff door, visitor
  flow, the panel's role column: tests and `scripts/simulate_phone.py`. Not
  verified: the real app in either mode, whether ARCore keeps its world still
  between the end of the recording and the moment the staff saves the door
  (the door is saved in that world without a new look at the room), and a
  visit on another day.
* **The second way to find the room exists as data and arithmetic only.**
  Place at an external service, the bridge and its error estimate are tested
  against a made-up service frame with known truth. No answer of the real
  service (ReactVision Advanced VPS) has been seen, so its frame conventions
  are an assumption, and the estimate of a bridge's error is a lower bound
  (see the table above and section 11 of the API document).
* **The Wi-Fi hint has only seen made-up networks.** The ordering of rooms is
  tested and was run with the simulator; no real phone has sent a real list.
  On Android the list needs the location permission and location switched on
  (section 12 of the API document) - the app has to work without it, and the
  server does.
* **Staff and visitor are not told apart by the server.** `X-Device-Role` is a
  label for the panel. Any device in the network can place or remove a door
  and delete a room (deleted rooms go to `data\maps\.trash`, nothing is
  erased). A staff PIN checked by the server is described as planned in
  section 10 of the API document and is not built.
* **No authentication, no TLS.** Intended for a trusted local network only
  (see "Connect a phone"). That includes the monitoring panel: anyone in the
  network who knows the address can open `/ui` and read the device logs.
* **The panel has only seen a simulated phone** and the app's PC-side test
  client. Its layout and the usage strip were checked with
  `scripts/simulate_phone.py`. The strip's "portal in place" and "inside" steps
  rely on what the app reports - the server cannot see them itself.
* **The server stopped answering for 13-17 s twice** during development; the
  cause is not known. A watchdog now records such moments (see "Monitoring
  panel").
* Timings on the development PC were measured while another application was
  using the same GPU (see the note in "Measured numbers").
