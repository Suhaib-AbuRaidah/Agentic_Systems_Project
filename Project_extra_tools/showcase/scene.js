import * as THREE from "three";
import { OrbitControls } from "three/addons/controls/OrbitControls.js";
import { RoomEnvironment } from "three/addons/environments/RoomEnvironment.js";
import { OBJLoader } from "three/addons/loaders/OBJLoader.js";
import { USDLoader } from "three/addons/loaders/USDLoader.js";
import { mergeGeometries } from "three/addons/utils/BufferGeometryUtils.js";

const element = (id) => document.getElementById(id);
const rendering = new URLSearchParams(location.search).has("render");
const radians = THREE.MathUtils.degToRad;
const modulo = THREE.MathUtils.euclideanModulo;
const one = new THREE.Vector3(1, 1, 1);
const PALETTE = [0x8798aa, 0x447db8, 0xe69447, 0x4aa997, 0xc1654d];

function applyUsdMaterials(node, shapes) {
  // Match the ordinary viewer's exported appearance overrides. The USDLoader
  // already owns texture binding and decoding.
  const byName = new Map(
    shapes.filter((shape) => shape.appearance).map((shape) => [shape.usd_name, shape.appearance]),
  );
  const only = byName.size === 1 ? byName.values().next().value : undefined;
  node.traverse((mesh) => {
    if (!mesh.isMesh) return;
    const spec = byName.get(mesh.name) ?? only;
    if (!spec) return;
    for (const material of [mesh.material].flat()) {
      material.color?.setRGB(...spec.base_color, THREE.SRGBColorSpace);
      if ("metalness" in material) material.metalness = spec.metallic;
      if ("roughness" in material) material.roughness = spec.roughness;
      if (spec.emissive) material.emissive?.setRGB(...spec.emissive, THREE.SRGBColorSpace);
      if (spec.opacity < 1) {
        material.opacity = spec.opacity;
        material.transparent = true;
        material.depthWrite = false;
      }
    }
  });
}

async function loadUsd(spec) {
  const usd = await new USDLoader().loadAsync(spec.asset_url + "model.usdz");
  const scope = usd.getObjectByName("rigid_bodies") ?? usd.getObjectByName("parts");
  if (!scope) throw new Error("USDZ body scope is missing");
  return new Map(spec.parts.map((part) => {
    const node = scope.children.find((child) => child.name === part.usd_name);
    if (!node) throw new Error(`USDZ body ${part.usd_name} is missing`);
    node.removeFromParent();
    applyUsdMaterials(node, part.shapes);
    return [part.name, node];
  }));
}

async function loadCad(spec, maps) {
  const loader = new OBJLoader();
  const entries = await Promise.all(Object.entries(spec.meshes).map(async ([name, parts], index) => {
    const batches = new Map();
    const body = new THREE.Group();
    const loaded = await Promise.all(parts.map(async (part) => {
      const fallback = new THREE.Color(PALETTE[index % PALETTE.length]).getRGB({}, THREE.SRGBColorSpace);
      const color = part.color ?? [fallback.r, fallback.g, fallback.b, 1];
      const url = part.texture ? spec.asset_url + part.texture : null;
      const key = JSON.stringify([color, url]);
      const object = await loader.loadAsync(spec.asset_url + part.file);
      return { color, url, key, object };
    }));
    for (const { color, url, key, object } of loaded) {
      if (!batches.has(key)) {
        if (url && !maps.has(url)) {
          maps.set(url, new THREE.TextureLoader().loadAsync(url).then((map) => {
            map.colorSpace = THREE.SRGBColorSpace;
            return map;
          }));
        }
        const [r, g, b, alpha = 1] = color;
        batches.set(key, {
          geometries: [],
          material: new THREE.MeshStandardMaterial({
            color: new THREE.Color().setRGB(r, g, b, THREE.SRGBColorSpace),
            map: url ? await maps.get(url) : null,
            roughness: 0.53,
            side: THREE.DoubleSide,
            opacity: alpha,
            transparent: alpha < 1,
            depthWrite: alpha >= 1,
          }),
        });
      }
      const batch = batches.get(key);
      object.updateMatrixWorld(true);
      object.traverse((child) => {
        if (!child.isMesh) return;
        child.geometry.applyMatrix4(child.matrixWorld);
        batch.geometries.push(child.geometry);
      });
    }
    for (const { geometries, material } of batches.values()) {
      // Adjacent FCStd features with the same display material can share one
      // draw call. Keep mixed attribute layouts as the original meshes.
      const layouts = new Set(geometries.map((geo) => Object.keys(geo.attributes).sort().join(",")));
      const merged = geometries.length > 1 && layouts.size === 1 ? mergeGeometries(geometries) : null;
      for (const geo of merged ? [merged] : geometries) body.add(new THREE.Mesh(geo, material));
      if (merged) geometries.forEach((geo) => geo.dispose());
    }
    return [name, body];
  }));
  return new Map(entries);
}

function sampleMotion(model, time) {
  const { seconds, cyclic, frames, interpolate } = model.motion;
  const t = (time * (model.spec.speed ?? 1)) + (model.spec.phase ?? 0);
  const phase = cyclic ? modulo(t, seconds) : seconds - Math.abs(modulo(t, seconds * 2) - seconds);
  const point = (phase / seconds) * (frames.length - 1);
  const lo = interpolate ? Math.floor(point) : Math.round(point);
  const hi = interpolate ? Math.min(frames.length - 1, lo + 1) : lo;
  const mix = interpolate ? point - lo : 0;
  const quaternion = new THREE.Quaternion();
  const p = new THREE.Vector3();
  model.nodes.forEach((node, index) => {
    const offset = index * 7;
    node.position.fromArray(frames[lo], offset);
    node.quaternion.fromArray(frames[lo], offset + 3).normalize();
    if (mix) {
      node.position.lerp(p.fromArray(frames[hi], offset), mix);
      node.quaternion.slerp(quaternion.fromArray(frames[hi], offset + 3).normalize(), mix);
    }
  });
}

function floorSign(label, bounds) {
  const canvas = document.createElement("canvas");
  canvas.width = 768;
  canvas.height = 88;
  const ctx = canvas.getContext("2d");
  ctx.fillStyle = "#eff3f7";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.fillStyle = "#527595";
  ctx.fillRect(0, 0, 10, canvas.height);
  ctx.fillStyle = "#2c4157";
  ctx.font = "600 39px system-ui";
  ctx.textAlign = "center";
  ctx.textBaseline = "middle";
  ctx.fillText(label, canvas.width / 2, canvas.height / 2, canvas.width - 68);
  const map = new THREE.CanvasTexture(canvas);
  map.colorSpace = THREE.SRGBColorSpace;
  map.anisotropy = 8;
  const width = THREE.MathUtils.clamp(bounds.getSize(new THREE.Vector3()).x * 0.8, 0.85, 1.65);
  const sign = new THREE.Mesh(
    new THREE.PlaneGeometry(width, width * canvas.height / canvas.width),
    new THREE.MeshBasicMaterial({ map, toneMapped: false }),
  );
  sign.position.set(bounds.getCenter(new THREE.Vector3()).x, bounds.min.y - 0.12, 0.004);
  return sign;
}

async function mechanism(spec, maps) {
  const parts = spec.format === "usdz" ? await loadUsd(spec) : await loadCad(spec, maps);
  const root = new THREE.Group();
  root.name = spec.label;
  const nodes = spec.motion.names.map((name) => {
    const node = parts.get(name);
    if (!node) throw new Error(`Motion has no matching mesh for ${name}`);
    node.position.set(0, 0, 0);
    node.quaternion.identity();
    node.scale.set(1, 1, 1);
    node.traverse((object) => {
      if (object.isMesh) {
        object.castShadow = true;
        object.receiveShadow = true;
      }
    });
    root.add(node);
    return node;
  });
  const heading = radians(spec.heading ?? 0);
  const rotation = new THREE.Matrix4().makeRotationZ(heading);
  const matrix = new THREE.Matrix4();
  const position = new THREE.Vector3();
  const quaternion = new THREE.Quaternion();
  const local = nodes.map((node) => new THREE.Box3().setFromObject(node));
  const swept = new THREE.Box3();
  const box = new THREE.Box3();
  // Fit the moving assembly envelope, not a single reference pose.
  for (const frame of spec.motion.frames) {
    local.forEach((bounds, index) => {
      const offset = index * 7;
      matrix.compose(position.fromArray(frame, offset),
        quaternion.fromArray(frame, offset + 3).normalize(), one).premultiply(rotation);
      swept.union(box.copy(bounds).applyMatrix4(matrix));
    });
  }
  const center = swept.getCenter(new THREE.Vector3());
  root.position.fromArray(spec.position).sub(new THREE.Vector3(center.x, center.y, swept.min.z));
  root.rotation.z = heading;
  const bounds = swept.translate(root.position);
  const model = { spec, nodes, root, bounds, motion: spec.motion };
  sampleMotion(model, 0);
  return model;
}

function cameraPath(settings, camera, bounds, aspect) {
  const angles = radians(camera.fov / 2);
  const viewAngle = Math.min(angles, Math.atan(Math.tan(angles) * aspect));
  const poses = settings.shots.map((shot) => {
    const box = bounds.get(shot.target);
    const center = box.getCenter(new THREE.Vector3());
    if (shot.offset) center.add(new THREE.Vector3(...shot.offset));
    const radius = box.getSize(new THREE.Vector3()).length() / 2;
    const azimuth = radians(shot.azimuth);
    const elevation = radians(shot.elevation);
    const distance = shot.distance * radius / Math.sin(viewAngle);
    const eye = new THREE.Vector3(
      Math.cos(azimuth) * Math.cos(elevation),
      Math.sin(azimuth) * Math.cos(elevation),
      Math.sin(elevation),
    ).multiplyScalar(distance).add(center);
    return { eye, center };
  });
  const location = new THREE.CatmullRomCurve3(poses.map((pose) => pose.eye), true);
  const target = new THREE.CatmullRomCurve3(poses.map((pose) => pose.center), true);
  const aim = new THREE.Vector3();
  return (time, duration) => {
    const hold = Math.min(settings.wide_hold ?? 0, duration / 4);
    const progress = THREE.MathUtils.clamp((time - hold) / (duration - 2 * hold), 0, 1);
    // Ease away from and back into the identical wide pose at the loop seam.
    const edge = 0.06;
    const ramp = (t) => t * t * (2 - t);
    const parameter = progress < edge ? edge * ramp(progress / edge) :
      progress > 1 - edge ? 1 - edge * ramp((1 - progress) / edge) : progress;
    location.getPoint(parameter, camera.position);
    target.getPoint(parameter, aim);
    camera.lookAt(aim);
    return aim;
  };
}

async function loadScene(data) {
  THREE.Cache.enabled = true;
  const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
  renderer.setPixelRatio(1);
  renderer.setSize(data.width, data.height, false);
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;
  element("stage").append(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xe5eaef);
  const room = new RoomEnvironment();
  const pmrem = new THREE.PMREMGenerator(renderer);
  scene.environment = pmrem.fromScene(room, 0.05).texture;
  scene.environmentIntensity = 0.65;
  room.dispose();
  pmrem.dispose();

  const maps = new Map();
  const models = await Promise.all(data.mechanisms.map((spec) => mechanism(spec, maps)));
  const bounds = new Map(models.map(({ spec, bounds }) => [spec.id, bounds]));
  const total = new THREE.Box3();
  for (const model of models) {
    scene.add(model.root);
    if (data.labels !== false) scene.add(floorSign(model.spec.label, model.bounds));
    total.union(model.bounds);
  }
  bounds.set("all", total);
  const center = total.getCenter(new THREE.Vector3());
  const size = total.getSize(new THREE.Vector3());
  scene.fog = new THREE.FogExp2(scene.background, 0.019);
  const floor = new THREE.Mesh(
    new THREE.PlaneGeometry(180, 180),
    new THREE.MeshStandardMaterial({ color: 0xcbd5df, roughness: 0.92 }),
  );
  floor.position.z = -0.008;
  floor.receiveShadow = true;
  scene.add(floor);
  scene.add(new THREE.HemisphereLight(0xe7f2ff, 0x9da3a9, 0.88));
  const key = new THREE.DirectionalLight(0xfff5e8, 2.8);
  key.position.copy(center).add(new THREE.Vector3(-3.8, -4.0, 8));
  key.target.position.copy(center);
  key.castShadow = true;
  key.shadow.mapSize.set(2048, 2048);
  const shadowRange = size.length() * 0.65 + 1;
  Object.assign(key.shadow.camera,
    { left: -shadowRange, right: shadowRange, bottom: -shadowRange, top: shadowRange, near: 0.1, far: 25 });
  key.shadow.normalBias = 0.004;
  key.shadow.bias = -0.00012;
  scene.add(key, key.target);
  const fill = new THREE.DirectionalLight(0xd9eaff, 1.05);
  fill.position.set(4, 2.5, 5);
  scene.add(fill);

  const camera = new THREE.PerspectiveCamera(data.camera.fov, data.width / data.height, 0.025, 250);
  camera.up.set(0, 0, 1);
  const path = cameraPath(data.camera, camera, bounds, camera.aspect);
  return { renderer, scene, models, camera, path };
}

function draw(view, data, time, following, controls) {
  for (const model of view.models) sampleMotion(model, time);
  if (following) {
    const aim = view.path(time, data.duration);
    if (controls) controls.target.copy(aim);
  } else {
    controls.update();
  }
  view.renderer.render(view.scene, view.camera);
}

async function renderVideo(view, data) {
  const gl = view.renderer.getContext();
  const device = gl.getExtension("WEBGL_debug_renderer_info");
  const gpu = gl.getParameter(device?.UNMASKED_RENDERER_WEBGL ?? gl.RENDERER);
  const placements = view.models.map(({ spec, bounds }) =>
    `${spec.id}: ${bounds.getSize(new THREE.Vector3()).toArray().map((n) => n.toFixed(2)).join(" × ")} m`);
  await fetch("/ready", {
    method: "POST",
    body: `WebGL: ${gpu}\nSwept extents: ${placements.join(" · ")}`,
  });
  const pixels = new Uint8Array(data.width * data.height * 4);
  for (let frame = 0; frame < data.frame_count; frame++) {
    draw(view, data, frame / data.fps, true);
    gl.readPixels(0, 0, data.width, data.height, gl.RGBA, gl.UNSIGNED_BYTE, pixels);
    if (gl.isContextLost()) throw new Error("The renderer lost its WebGL context");
    const response = await fetch(`/frame/${frame}`, { method: "POST", body: pixels });
    if (!response.ok) throw new Error(`Could not stream frame ${frame}: ${response.status}`);
  }
}

function preview(view, data) {
  const controls = new OrbitControls(view.camera, view.renderer.domElement);
  controls.enableDamping = true;
  controls.enabled = false;
  const scrub = element("scrub");
  const play = element("play");
  const camera = element("camera");
  let playing = true;
  let following = true;
  let time = 0;
  let previous = performance.now();
  scrub.max = data.duration;
  play.onclick = () => {
    playing = !playing;
    play.textContent = playing ? "Pause" : "Play";
  };
  camera.onclick = () => {
    following = !following;
    camera.setAttribute("aria-pressed", String(following));
    controls.enabled = !following;
  };
  scrub.oninput = () => {
    time = Number(scrub.value);
    if (playing) play.click();
  };
  element("controls").hidden = false;
  element("status").hidden = true;
  function animate(timestamp) {
    if (playing) time = modulo(time + (timestamp - previous) / 1000, data.duration);
    previous = timestamp;
    draw(view, data, time, following, controls);
    scrub.value = time;
    element("time").value = `${time.toFixed(2)} / ${data.duration.toFixed(2)} s`;
    requestAnimationFrame(animate);
  }
  requestAnimationFrame(animate);
}

try {
  if (rendering) document.body.classList.add("rendering");
  const response = await fetch("/scene.json");
  if (!response.ok) throw new Error("The scene configuration could not be loaded");
  const data = await response.json();
  const view = await loadScene(data);
  if (rendering) await renderVideo(view, data);
  else preview(view, data);
} catch (error) {
  console.error(error);
  element("status").textContent = error.message;
  if (rendering) await fetch("/error", { method: "POST", body: String(error).slice(0, 4000) });
}
