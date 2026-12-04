"use strict";

// ID로 화면 요소를 찾는다.
const byId = id => document.getElementById(id);
const frameButtons = Array.from(document.querySelectorAll("[data-frame]"));
const stateNames = {vacant: "빈자리", occupied: "주차 중", unknown: "판정 보류", unobservable: "판정 대상 제외"};
const colors = {vacant: "#4df19a", occupied: "#94d6fa", unknown: "#ffcb67", unobservable: "#d3d8d8"};
const dateFormat = new Intl.DateTimeFormat("ko-KR", {
  timeZone: "Asia/Seoul", month: "2-digit", day: "2-digit", hour: "2-digit",
  minute: "2-digit", second: "2-digit", hourCycle: "h23"
});
let result = null;
let objectURL = null;
let selected = /^#U\d{2}$/.test(location.hash) ? location.hash.slice(1) : "";
let pending = null;
let frameChoice = "live";
let failed = false;
let retryReviewFrame = "";
let timer;
let nextLiveRefreshAt = 0;
let reconnectDelay = 0;
let healthCheck = null;

// 지도에 그릴 SVG 요소를 만든다.
function svg(tag, attrs) {
  const el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
}

// 서버 연결이나 사진 갱신 상태를 화면에 표시한다.
function status(label, live = false) {
  byId("status").lastElementChild.textContent = label;
  byId("status").dataset.state = live ? "live" : "waiting";
}

// 사진 시각과 갱신 결과에 맞춰 상태 문구를 바꾼다.
function updateAge() {
  if (!result) return;
  if (frameChoice !== "live") {
    byId("count-title").textContent = "저장 사진의 빈자리 추정";
    status("저장 사진");
    return;
  }
  const modified = result.sourceModified ? Date.parse(result.sourceModified) : NaN;
  const stale = !Number.isFinite(modified) || Date.now() - modified > 180000;
  byId("count-title").textContent = result.review ? "재분석한 사진의 빈자리 추정"
    : (failed || stale) ? "마지막 사진의 빈자리 추정" : "CNN이 추정한 빈자리";
  if (failed) status("갱신 실패 · 마지막 사진");
  else if (result.review && !byId("auto").checked) status("재분석한 사진 · 수동 갱신");
  else if (stale) status("사진 시각 확인 필요");
  else if (!byId("auto").checked) status("수동 갱신");
  else status("최신 사진", true);
}

// 선택한 주차칸을 확대하고 판정 근거를 표시한다.
function choose(id) {
  byId("grid-" + selected)?.setAttribute("aria-pressed", "false");
  byId("map-" + selected)?.classList.remove("selected");
  byId("map-label")?.remove();
  selected = id;
  const bay = result?.bays.find(item => item.id === selected);
  const crop = byId("bay-crop");
  crop.replaceChildren();
  crop.toggleAttribute("hidden", !bay);
  if (!bay) {
    byId("detail").textContent = "";
    return;
  }
  byId("grid-" + selected).setAttribute("aria-pressed", "true");
  byId("map-" + selected).classList.add("selected");
  const xs = bay.polygon.map(p => p[0]), ys = bay.polygon.map(p => p[1]);
  const label = svg("text", {id: "map-label", x: xs.reduce((sum, x) => sum + x, 0) / xs.length,
    y: Math.min(...ys) - result.width * .005, "font-size": result.width * .018});
  label.textContent = selected;
  byId("polygons").append(label);
  const kind = {accessible:"장애인 전용 표시", marked:"전용 표시"}[bay.kind];
  const afterReview = result.review && (bay.state === "unknown" || result.review.resolvedIds.includes(bay.id));
  byId("detail").textContent = [bay.id, (afterReview ? "재분석 후 " : "") + stateNames[bay.state],
    bay.partialView ? "부분 관측" : kind, bay.reason || bay.evidence].filter(Boolean).join(" · ");
  if (bay.vehicleBox) {
    const [x1, y1, x2, y2] = bay.vehicleBox;
    xs.push(x1, x2); ys.push(y1, y2);
  }
  const left = Math.min(...xs), right = Math.max(...xs), top = Math.min(...ys), bottom = Math.max(...ys);
  const width = Math.min(result.width, Math.max(120, (right - left) * 1.5, (bottom - top) * 2.2));
  const height = width * .56;
  const x = Math.max(0, Math.min(result.width - width, (left + right - width) / 2));
  const y = Math.max(0, Math.min(result.height - height, (top + bottom - height) / 2));
  crop.setAttribute("viewBox", [x, y, width, height].join(" "));
  crop.setAttribute("aria-label", bay.id + " 원본 확대 · " + stateNames[bay.state]);
  crop.append(svg("image", {href: objectURL, width: result.width, height: result.height}));
  crop.append(svg("polygon", {points: byId("map-" + bay.id).getAttribute("points"), fill: "none",
    stroke: colors[bay.state], "stroke-width": 1.5, "vector-effect": "non-scaling-stroke"}));
  const evidence = bay.state === "occupied" ? bay.vehicleBox : bay.markBox;
  if (evidence) {
    const [x1, y1, x2, y2] = evidence;
    crop.append(svg("rect", {x:x1, y:y1, width:x2-x1, height:y2-y1, fill:"none", stroke:"#ffe25b",
      "stroke-width":1.5, "stroke-dasharray":"4 3", "vector-effect":"non-scaling-stroke"}));
  }
}

// 보류 칸의 재검사 버튼과 결과를 표시한다.
function reviewControls(reviewing = false) {
  const tools = byId("review-tools");
  tools.hidden = frameChoice !== "live" || !result;
  if (tools.hidden) return;
  const button = byId("review");
  const unknown = result.unknownCount;
  const reviewed = result.review;
  button.hidden = reviewed || !unknown || reviewing || result.frameId !== retryReviewFrame;
  button.disabled = Boolean(pending) || button.hidden;
  const summary = byId("review-summary");
  const links = byId("review-bays");
  links.replaceChildren();
  if (reviewing) {
    summary.textContent = "첫 판정 완료 · 보류 " + unknown + "칸 재분석 중…";
  } else if (reviewed) {
    summary.textContent = "재분석 " + reviewed.examined + "칸 중 빈자리 " + reviewed.vacant
      + "칸 · 주차 중 " + reviewed.occupied + "칸 · 보류 " + reviewed.remaining + "칸";
    for (const id of reviewed.resolvedIds) {
      const bay = result.bays.find(item => item.id === id);
      if (!bay) continue;
      const chip = document.createElement("button");
      chip.type = "button"; chip.textContent = id + " " + stateNames[bay.state];
      chip.dataset.id = id;
      links.append(chip);
    }
  } else {
    summary.textContent = unknown ? "" : "첫 판정 완료 · 보류된 칸 없음";
  }
}

// 사진 위에 차량과 주차칸을 그리고 상태별 칸 수를 표시한다.
function render() {
  const scene = byId("scene"), vehicles = byId("vehicles"), polygons = byId("polygons");
  scene.removeAttribute("hidden");
  scene.setAttribute("viewBox", [0, 0, result.width, result.height].join(" "));
  byId("placeholder").hidden = true;
  byId("photo").setAttribute("width", result.width);
  byId("photo").setAttribute("height", result.height);
  byId("photo").setAttribute("href", objectURL);
  vehicles.replaceChildren(); polygons.replaceChildren();
  vehicles.toggleAttribute("hidden", !byId("show-vehicles").checked);
  polygons.toggleAttribute("hidden", !byId("show-bays").checked);
  const boxes = result.vehicles.map(vehicle => vehicle.box);
  const counts = {vacant: 0, occupied: 0, unknown: 0, unobservable: 0};
  const buttons = document.createDocumentFragment();
  for (const bay of result.bays) {
    counts[bay.state]++;
    if (bay.vehicleBox && bay.state === "occupied" && result.review?.resolvedIds.includes(bay.id)
        && !boxes.some(box => box.every((v, i) => v === bay.vehicleBox[i]))) boxes.push(bay.vehicleBox);
    const label = bay.id + " · " + stateNames[bay.state];
    const polygon = svg("polygon", {id: "map-" + bay.id, "data-id": bay.id,
      points: bay.polygon.map(p => p.join(",")).join(" "), fill: colors[bay.state],
      stroke: colors[bay.state], "vector-effect": "non-scaling-stroke"});
    if (bay.state === "unobservable") polygon.setAttribute("stroke-dasharray", "3 4");
    const title = svg("title", {}); title.textContent = label;
    polygon.append(title); polygons.append(polygon);
    const button = document.createElement("button");
    button.type = "button"; button.className = bay.state; button.dataset.id = bay.id;
    button.id = "grid-" + bay.id;
    button.textContent = bay.id;
    button.title = label;
    button.setAttribute("aria-label", button.title);
    button.setAttribute("aria-pressed", "false");
    buttons.append(button);
  }
  result.unknownCount = counts.unknown;
  for (const [x, y, right, bottom] of boxes) {
    vehicles.append(svg("rect", {x, y, width: right - x, height: bottom - y, fill: "none",
      stroke: "#ffe25b", "stroke-width": 2, "stroke-dasharray": "6 3", "vector-effect": "non-scaling-stroke"}));
  }
  byId("bay-grid").replaceChildren(buttons);
  for (const key of ["vacant", "occupied", "unknown"]) byId(key).textContent = counts[key];
  byId("total").textContent = (result.bays.length - counts.unobservable) + "칸";
  choose(selected);
  const time = byId("timestamp");
  byId("show-example").hidden = frameChoice === "live";
  const stamp = result.sourceModified || (frameChoice === "live" ? result.fetchedAt : null);
  if (stamp) time.dateTime = stamp; else time.removeAttribute("datetime");
  const prefix = frameChoice !== "live" ? "저장 원본 " : (result.sourceModified ? "원본 갱신 " : "수신 ");
  time.textContent = stamp ? prefix + dateFormat.format(new Date(stamp)) + " (한국 시각)" : (result.timeLabel || "낮 촬영 · 정확한 시각 미공개");
  updateAge();
}

// 로컬 서버에 데이터를 요청한다.
async function fetchFromServer(url, signal, method = "GET") {
  try {
    return await fetch(url, {method, signal, cache: "no-store"});
  } catch (error) {
    if (signal.aborted) throw error;
    throw new Error("로컬 분석 서버에 연결할 수 없습니다.", {cause: error});
  }
}

// 서버가 보낸 사진을 열어 표시용 주소와 크기를 구한다.
async function decodeCameraPhoto(response) {
  const url = URL.createObjectURL(await response.blob());
  const image = new Image();
  image.src = url;
  try {
    await image.decode();
    return {url, width: image.naturalWidth, height: image.naturalHeight};
  } catch (error) {
    URL.revokeObjectURL(url);
    throw error;
  }
}

// 분석 중에 보여 준 원본 사진을 숨긴다.
function hidePreview() {
  const image = byId("preview");
  image.hidden = true;
  image.removeAttribute("src");
}

// 서버 연결이 복구되면 실시간 사진을 다시 요청한다.
async function checkServer() {
  if (!reconnectDelay || pending || healthCheck || document.hidden || frameChoice !== "live") return;
  const controller = new AbortController();
  healthCheck = controller;
  const timeout = setTimeout(() => controller.abort(), 3000);
  let ready = false;
  try {
    const response = await fetch("/api/health", {cache: "no-store", signal: controller.signal});
    ready = response.ok && (await response.text()).startsWith("ueda-parking-cnn/");
  } catch {
  } finally {
    clearTimeout(timeout);
  }
  if (healthCheck !== controller) return;
  healthCheck = null;
  if (ready && !document.hidden) {
    void refresh({reconnecting: true});
  } else {
    reconnectDelay = Math.min(reconnectDelay * 2, 30000);
    schedule();
  }
}

// 사진과 판정 결과를 받아 화면을 갱신한다.
async function refresh({recompute = false, review = false, reconnecting = false} = {}) {
  if (pending) return;
  const live = frameChoice === "live";
  if (review && (!live || !result?.unknownCount || result.review)) return;
  const frameId = result?.frameId;
  clearTimeout(timer);
  reconnectDelay = 0;
  healthCheck?.abort();
  healthCheck = null;
  if (!review && live) nextLiveRefreshAt = performance.now() + 60000;
  byId("refresh").disabled = true;
  const notice = byId("notice"), controller = new AbortController();
  pending = controller;
  reviewControls(review);
  if (!result) {
    notice.dataset.error = "false";
    notice.textContent = live ? "공식 카메라 사진을 받아 차량을 검출하고 있습니다." : "저장 사진의 분석 결과를 불러오고 있습니다.";
    byId("placeholder").textContent = live ? "공식 카메라 사진을 받는 중" : "저장 사진 불러오는 중";
    byId("timestamp").textContent = "사진을 불러오는 중";
    status("분석 중");
  }
  const firstLive = live && !result;
  let timeout = live ? null : setTimeout(() => controller.abort(), 180000);
  let url = review ? "/api/ueda/review?frame=" + encodeURIComponent(frameId)
    : live ? "/api/ueda/result" : "/api/ueda/history/" + frameChoice + "/result" + (recompute ? "?force=1" : "");
  let previewId;
  let photo;
  let autoReview = false;
  let retryableReview = review;
  let failureTitle = review ? "보류 칸 재분석 실패" : "분석 결과를 받지 못했습니다";
  try {
    if (firstLive) {
      timeout = setTimeout(() => controller.abort(), 30000);
      const response = await fetchFromServer("/api/ueda.jpg", controller.signal);
      if (!response.ok) {
        failureTitle = "공식 카메라 사진 수신 실패";
        const message = await response.json().catch(() => ({}));
        throw new Error(message.error || "공식 카메라에서 사진을 받지 못했습니다.");
      }
      previewId = response.headers.get("X-Frame-Id");
      if (!/^[a-f0-9]{64}$/.test(previewId || "")) throw new Error("원본 사진을 식별할 수 없습니다. 분석 서버를 다시 실행해 주세요.");
      const modified = Date.parse(response.headers.get("X-Source-Last-Modified") || response.headers.get("Last-Modified") || "");
      if (!Number.isFinite(modified)) throw new Error("원본 사진의 갱신 시각을 확인할 수 없습니다.");
      photo = await decodeCameraPhoto(response);
      if (pending !== controller) return;
      if (controller.signal.aborted) throw new DOMException("Timed out", "AbortError");
      clearTimeout(timeout);
      const preview = byId("preview"), stamp = byId("timestamp");
      preview.src = photo.url;
      preview.hidden = false;
      byId("placeholder").hidden = true;
      stamp.dateTime = new Date(modified).toISOString();
      stamp.textContent = "원본 갱신 " + dateFormat.format(modified) + " (한국 시각)";
      status("사진 수신 · 95칸 분석 중");
      notice.textContent = "사진을 받았습니다. CNN 판정이 끝나면 이 사진에 칸별 결과를 표시합니다.";
      url += "?frame=" + previewId;
      timeout = setTimeout(() => {
        if (pending === controller) notice.textContent = "같은 사진의 95칸을 계속 분석하고 있습니다. 완료되면 결과가 표시됩니다.";
      }, 180000);
    }
    const response = await fetchFromServer(url, controller.signal, review ? "POST" : "GET");
    if (!response.ok) {
      const message = await response.json().catch(() => ({}));
      if (live && response.status === 503 && response.headers.has("Retry-After")) {
        failureTitle = "공식 카메라 사진 수신 실패";
      }
      if (review && response.status === 410 && pending === controller) {
        retryableReview = false;
        throw new Error("서버의 사진 보관 시간이 지났습니다. ‘최신 사진 받기’를 눌러 주세요.");
      }
      throw new Error(message.error || "카메라 서버에서 분석 결과를 받지 못했습니다.");
    }
    const fresh = await response.json();
    if (pending !== controller) return;
    if (!fresh.frameId || !fresh.bays?.length || !Array.isArray(fresh.vehicles)
        || fresh.bays.some(b => !Object.hasOwn(stateNames, b.state))
        || (fresh.review && !Array.isArray(fresh.review.resolvedIds))) throw new Error("분석 결과 형식을 읽을 수 없습니다.");
    if (review && (fresh.frameId !== frameId || !fresh.review)) throw new Error("현재 사진의 재분석 결과를 확인할 수 없습니다.");
    if (previewId && fresh.frameId !== previewId) throw new Error("분석 결과와 받은 사진이 일치하지 않습니다. 최신 사진을 다시 받아 주세요.");
    if (fresh.frameId !== result?.frameId) {
      if (!photo) {
        const frame = await fetchFromServer(fresh.imageUrl, controller.signal);
        if (!frame.ok) throw new Error("분석에 사용한 원본 사진을 받지 못했습니다.");
        photo = await decodeCameraPhoto(frame);
      }
      if (pending !== controller) return;
      if (photo.width !== fresh.width || photo.height !== fresh.height) throw new Error("카메라 사진의 크기가 분석 결과와 다릅니다.");
      if (objectURL) URL.revokeObjectURL(objectURL);
      objectURL = photo.url;
      photo = null;
    }
    if (fresh.review || fresh.frameId !== retryReviewFrame) retryReviewFrame = "";
    if (!review) failed = false;
    result = fresh;
    notice.dataset.error = "false"; notice.textContent = "";
    render();
    if (firstLive) hidePreview();
    autoReview = live && !review && !fresh.review && fresh.frameId !== retryReviewFrame && result.unknownCount > 0;
  } catch (error) {
    if (pending !== controller) return;
    if (review) retryReviewFrame = retryableReview ? frameId : "";
    else failed = true;
    let description = error.message;
    if (controller.signal.aborted) {
      failureTitle = firstLive ? "공식 사진 수신 시간 초과" : "분석 서버 응답 시간 초과";
      description = firstLive ? "공식 원본 사진을 시간 안에 받지 못했습니다. ‘최신 사진 받기’로 다시 요청해 주세요." : "정해진 시간 안에 분석을 마치지 못했습니다.";
    } else if (error.cause instanceof TypeError || (error instanceof TypeError && /fetch|network|load failed|terminated/i.test(error.message))) {
      failureTitle = "로컬 분석 서버 연결 끊김";
      const retryAction = review ? "보류 칸 재분석 다시 시도" : live ? "최신 사진 받기" : "다시 분석";
      description = "프로젝트 폴더에서 ‘우에다 주차장 실행.cmd’를 열고 서버 창을 켜 두세요. ‘" + retryAction + "’로 다시 연결할 수 있습니다.";
      if (firstLive && !reconnecting) {
        reconnectDelay = 4000;
        description += " 서버가 연결되면 사진을 한 번 다시 요청합니다.";
      }
    } else if (error instanceof SyntaxError) {
      description = "분석 서버가 올바른 형식의 결과를 보내지 않았습니다.";
    } else if (error.name === "EncodingError") {
      description = "분석에 사용한 원본 사진을 읽지 못했습니다.";
    }
    notice.dataset.error = "true";
    notice.textContent = description + (!review && result ? " 마지막으로 분석한 사진을 표시합니다." : "");
    if (result) updateAge();
    else {
      hidePreview();
      status(failureTitle);
      byId("placeholder").hidden = false;
      byId("placeholder").textContent = failureTitle;
      byId("timestamp").textContent = "분석 결과 없음";
      byId("timestamp").removeAttribute("datetime");
    }
  } finally {
    if (photo) URL.revokeObjectURL(photo.url);
    clearTimeout(timeout);
    if (pending === controller) {
      pending = null; byId("refresh").disabled = false;
      if (autoReview) {
        void refresh({review: true});
      } else {
        reviewControls();
        schedule();
      }
    }
  }
}

// 다음 사진 갱신이나 서버 재연결 시각을 예약한다.
function schedule() {
  clearTimeout(timer);
  if (pending || frameChoice !== "live" || document.hidden) return;
  if (reconnectDelay) {
    if (!healthCheck) timer = setTimeout(checkServer, reconnectDelay);
  } else if (byId("auto").checked) {
    timer = setTimeout(refresh, Math.max(0, nextLiveRefreshAt - performance.now()));
  }
}

// 선택한 실시간 사진이나 저장 사진으로 전환한다.
function changeFrame(id) {
  if (id === frameChoice) return;
  pending?.abort(); pending = null;
  hidePreview();
  frameChoice = id; result = null; failed = false; retryReviewFrame = "";
  const live = id === "live";
  if (live) selected = "";
  for (const button of frameButtons) button.setAttribute("aria-pressed", String(button.dataset.frame === id));
  byId("auto").disabled = !live;
  byId("auto").parentElement.hidden = !live;
  byId("refresh").textContent = live ? "최신 사진 받기" : "다시 분석";
  byId("scene").setAttribute("hidden", "");
  byId("show-example").hidden = true;
  byId("placeholder").hidden = false;
  byId("count-title").textContent = live ? "CNN이 추정한 빈자리" : "저장 사진의 빈자리 추정";
  for (const key of ["vacant","occupied","unknown","total"]) byId(key).textContent = "—";
  byId("bay-grid").replaceChildren(); choose(selected);
  refresh();
}

if (location.protocol === "file:") {
  byId("notice").textContent = ""; byId("local-help").hidden = false;
  byId("auto").checked = false; byId("auto").disabled = true;
  byId("refresh").disabled = true; status("서버 실행 필요");
  byId("placeholder").textContent = "로컬 분석 서버를 실행해 주세요";
  for (const button of frameButtons) button.disabled = true;
  byId("timestamp").textContent = "분석 결과 없음";
} else {
  byId("refresh").addEventListener("click", () => refresh({recompute: frameChoice !== "live"}));
  byId("review").addEventListener("click", () => refresh({review: true}));
  for (const button of frameButtons) button.addEventListener("click", () => changeFrame(button.dataset.frame));
  for (const group of ["polygons", "bay-grid", "review-bays"]) {
    byId(group).addEventListener("click", event => {
      const id = event.target.closest("[data-id]")?.dataset.id;
      if (id) choose(group !== "review-bays" && selected === id ? "" : id);
    });
  }
  byId("show-example").addEventListener("click", () => {
    choose("U07");
    byId("bay-crop").scrollIntoView({block: "nearest"});
  });
  byId("auto").addEventListener("change", () => { updateAge(); schedule(); });
  document.addEventListener("visibilitychange", schedule);
  for (const [toggle, group] of [["show-bays", "polygons"], ["show-vehicles", "vehicles"]]) {
    byId(toggle).addEventListener("change", event => byId(group).toggleAttribute("hidden", !event.target.checked));
  }
  setInterval(updateAge, 10000);
  const initialFrame = new URLSearchParams(location.search).get("frame");
  if (initialFrame !== frameChoice && frameButtons.some(button => button.dataset.frame === initialFrame)) changeFrame(initialFrame);
  else refresh();
}
