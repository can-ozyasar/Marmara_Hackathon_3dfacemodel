import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { GLTFExporter } from 'three/examples/jsm/exporters/GLTFExporter.js'
import { pointMm, vertexNormals, type MeshData, type Rig } from './nose/deform'
import { VIEW_BY_ID, type ViewName } from './nose/views'
import { buildRefiner, refine, type Refiner } from './nose/refine'

export type CompareMode = 'edit' | 'side' | 'curtain'
export type Zoom = 'face' | 'nose'

const FOV = 24

interface Tween {
  from: THREE.Vector3
  to: THREE.Vector3
  fromTarget: THREE.Vector3
  toTarget: THREE.Vector3
  start: number
  duration: number
}

function heatColor(mm: number, out: THREE.Color): THREE.Color {
  const t = Math.min(1, mm / 3)
  if (t < 0.02) return out.setRGB(0.78, 0.78, 0.8)
  // light grey -> blue -> yellow -> red
  const stops: [number, [number, number, number]][] = [
    [0, [0.6, 0.72, 0.95]],
    [0.33, [0.2, 0.45, 1.0]],
    [0.66, [1.0, 0.85, 0.2]],
    [1, [0.95, 0.15, 0.1]],
  ]
  for (let i = 1; i < stops.length; i++) {
    if (t <= stops[i][0]) {
      const [t0, c0] = stops[i - 1]
      const [t1, c1] = stops[i]
      const f = (t - t0) / (t1 - t0)
      return out.setRGB(c0[0] + (c1[0] - c0[0]) * f, c0[1] + (c1[1] - c0[1]) * f, c0[2] + (c1[2] - c0[2]) * f)
    }
  }
  return out.setRGB(0.95, 0.15, 0.1)
}

function makeScene() {
  const scene = new THREE.Scene()
  scene.add(new THREE.HemisphereLight(0xffffff, 0x8a8f99, 1.85))
  const key = new THREE.DirectionalLight(0xffffff, 1.05)
  scene.add(key)
  scene.add(key.target)
  const backL = new THREE.DirectionalLight(0xffffff, 0.55)
  backL.position.set(0.7, 0.4, -1.2)
  scene.add(backL)
  const backR = new THREE.DirectionalLight(0xffffff, 0.55)
  backR.position.set(-0.7, 0.4, -1.2)
  scene.add(backR)
  return { scene, key }
}

export class NoseViewer {
  readonly renderer: THREE.WebGLRenderer
  readonly camera: THREE.PerspectiveCamera
  readonly controls: OrbitControls
  private before = makeScene()
  private after = makeScene()
  private mesh?: MeshData
  private rig?: Rig
  private geomBefore = new THREE.BufferGeometry()
  private geomAfter = new THREE.BufferGeometry()
  private texture?: THREE.Texture
  private skinBefore = new THREE.MeshStandardMaterial({
    roughness: 0.82,
    metalness: 0,
    transparent: true,
    alphaTest: 0.04,
    depthWrite: true,
  })
  private skinAfter = new THREE.MeshStandardMaterial({
    roughness: 0.82,
    metalness: 0,
    transparent: true,
    alphaTest: 0.04,
    depthWrite: true,
  })
  private heatMat = new THREE.MeshStandardMaterial({ vertexColors: true, roughness: 0.7 })
  private meshAfter = new THREE.Mesh(this.geomAfter, this.skinAfter)
  private measureGroup = new THREE.Group()
  private tween?: Tween
  private resizeObserver: ResizeObserver
  private positionsAfter?: Float32Array
  private backZ = -0.1
  private refiner?: Refiner
  private refinedBase?: Float32Array
  private refinedAfter?: Float32Array
  mode: CompareMode = 'edit'
  split = 0.5
  heatmap = false
  onFrame?: () => void

  private container: HTMLElement

  constructor(container: HTMLElement) {
    this.container = container
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true })
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    this.renderer.outputColorSpace = THREE.SRGBColorSpace
    this.renderer.setClearColor(0x000000, 0)
    container.appendChild(this.renderer.domElement)
    this.renderer.domElement.style.display = 'block'
    this.renderer.domElement.style.touchAction = 'none'

    this.camera = new THREE.PerspectiveCamera(FOV, 1, 0.01, 10)
    this.camera.position.set(0, 0, 0.6)
    this.controls = new OrbitControls(this.camera, this.renderer.domElement)
    this.controls.enableDamping = true
    this.controls.dampingFactor = 0.12
    this.controls.minDistance = 0.12
    this.controls.maxDistance = 1.4
    this.controls.addEventListener('start', () => (this.tween = undefined))

    this.before.scene.add(new THREE.Mesh(this.geomBefore, this.skinBefore))
    this.after.scene.add(this.meshAfter)
    this.after.scene.add(this.measureGroup)

    this.resizeObserver = new ResizeObserver(() => this.resize())
    this.resizeObserver.observe(container)
    this.resize()
    this.renderer.setAnimationLoop(() => this.frame())
  }

  async load(mesh: MeshData, rig: Rig, textureUrl: string) {
    this.mesh = mesh
    this.rig = rig
    const nasionY = mesh.verts[3 * rig.anchors.nasion + 1]
    let back = Infinity
    for (let i = 0; i < rig.mirror.length; i++)
      if (Math.abs(mesh.verts[3 * i + 1] - nasionY) < 0.03) back = Math.min(back, mesh.verts[3 * i + 2])
    this.backZ = Number.isFinite(back) ? back : -0.1
    const tex = await new THREE.TextureLoader().loadAsync(textureUrl)
    tex.flipY = false
    tex.colorSpace = THREE.SRGBColorSpace
    tex.anisotropy = this.renderer.capabilities.getMaxAnisotropy()
    this.texture?.dispose()
    this.texture = tex
    this.skinBefore.map = tex
    this.skinAfter.map = tex
    this.skinBefore.needsUpdate = true
    this.skinAfter.needsUpdate = true

    const r = buildRefiner(rig.flameFaces, rig.nV, mesh.vmapping, mesh.uv, mesh.faces)
    this.refiner = r
    this.refinedBase = refine(r, mesh.verts)
    for (const g of [this.geomBefore, this.geomAfter]) {
      const n = r.vmapping.length
      g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(n * 3), 3))
      g.setAttribute('normal', new THREE.BufferAttribute(new Float32Array(n * 3), 3))
      g.setAttribute('uv', new THREE.BufferAttribute(r.uv, 2))
      g.setIndex(new THREE.BufferAttribute(r.faces, 1))
    }
    this.geomAfter.setAttribute('color', new THREE.BufferAttribute(new Float32Array(r.vmapping.length * 3), 3))
    this.writePositions(this.geomBefore, this.refinedBase)
    this.setAfter(mesh.verts)
    this.goToView('front', 'face', false)
  }

  private writePositions(g: THREE.BufferGeometry, flame: Float32Array) {
    const vm = this.refiner!.vmapping
    const normals = vertexNormals(flame, this.refiner!.flameFaces)
    const pos = g.getAttribute('position') as THREE.BufferAttribute
    const nor = g.getAttribute('normal') as THREE.BufferAttribute
    for (let i = 0; i < vm.length; i++) {
      const s = 3 * vm[i]
      pos.setXYZ(i, flame[s], flame[s + 1], flame[s + 2])
      nor.setXYZ(i, normals[s], normals[s + 1], normals[s + 2])
    }
    pos.needsUpdate = true
    nor.needsUpdate = true
    g.computeBoundingSphere()
  }

  setAfter(flame: Float32Array) {
    this.positionsAfter = flame
    this.refinedAfter = refine(this.refiner!, flame)
    this.writePositions(this.geomAfter, this.refinedAfter)
    if (this.heatmap) this.updateHeat()
  }

  setHeatmap(on: boolean) {
    this.heatmap = on
    this.meshAfter.material = on ? this.heatMat : this.skinAfter
    if (on) this.updateHeat()
  }

  private updateHeat() {
    if (!this.refiner || !this.refinedBase || !this.refinedAfter) return
    const base = this.refinedBase
    const after = this.refinedAfter
    const col = this.geomAfter.getAttribute('color') as THREE.BufferAttribute
    const c = new THREE.Color()
    this.refiner.vmapping.forEach((v, i) => {
      const mm = Math.hypot(after[3 * v] - base[3 * v], after[3 * v + 1] - base[3 * v + 1], after[3 * v + 2] - base[3 * v + 2]) * 1000
      heatColor(mm, c)
      col.setXYZ(i, c.r, c.g, c.b)
    })
    col.needsUpdate = true
  }

  /** Draws measurement polylines between anchors on the edited mesh. */
  setMeasureLines(lines: string[][] | null) {
    this.measureGroup.clear()
    if (!lines || !this.rig || !this.positionsAfter) return
    const mat = new THREE.LineBasicMaterial({ color: 0x5eead4, depthTest: false, transparent: true })
    const dotMat = new THREE.MeshBasicMaterial({ color: 0x5eead4, depthTest: false })
    const dotGeom = new THREE.SphereGeometry(0.0008, 10, 10)
    for (const names of lines) {
      const pts = names.map((n) => {
        const p = pointMm(this.positionsAfter!, this.rig!.anchors[n])
        return new THREE.Vector3(p[0] / 1000, p[1] / 1000, p[2] / 1000 + 0.0006)
      })
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), mat)
      line.renderOrder = 10
      this.measureGroup.add(line)
      for (const p of pts) {
        const d = new THREE.Mesh(dotGeom, dotMat)
        d.position.copy(p)
        d.renderOrder = 11
        this.measureGroup.add(d)
      }
    }
  }

  private framing(view: ViewName, zoom: Zoom) {
    const P = (n: string) => {
      const p = pointMm(this.mesh!.verts, this.rig!.anchors[n])
      return new THREE.Vector3(p[0] / 1000, p[1] / 1000, p[2] / 1000)
    }
    const nasion = P('nasion')
    const sub = P('subnasale')
    const tip = P('pronasale')
    const dir = new THREE.Vector3(...VIEW_BY_ID[view].dir).normalize()
    if (zoom === 'nose') {
      const target = new THREE.Vector3(0, (nasion.y + sub.y) / 2, tip.z - 0.015)
      return { target, position: target.clone().addScaledVector(dir, 0.3) }
    }
    if (view === 'below') {
      const target = new THREE.Vector3(0, sub.y + 0.005, tip.z - 0.04)
      return { target, position: target.clone().addScaledVector(dir, 0.5) }
    }
    // Centre on the skull so profiles are balanced, not just on the face.
    const target = new THREE.Vector3(0, (nasion.y + sub.y) / 2 + 0.012, (tip.z + this.backZ) / 2)
    return { target, position: target.clone().addScaledVector(dir, 0.72) }
  }

  goToView(view: ViewName, zoom: Zoom = 'face', animate = true) {
    if (!this.mesh) return
    const { target, position } = this.framing(view, zoom)
    if (!animate) {
      this.tween = undefined
      this.camera.position.copy(position)
      this.controls.target.copy(target)
      this.controls.update()
      return
    }
    this.tween = {
      from: this.camera.position.clone(),
      to: position,
      fromTarget: this.controls.target.clone(),
      toTarget: target,
      start: performance.now(),
      duration: 550,
    }
  }

  private resize() {
    const w = this.container.clientWidth
    const h = this.container.clientHeight
    if (w === 0 || h === 0) return
    this.renderer.setSize(w, h, false)
    this.renderer.domElement.style.width = `${w}px`
    this.renderer.domElement.style.height = `${h}px`
  }

  private syncLights(camera: THREE.Camera, target: THREE.Vector3) {
    for (const s of [this.before, this.after]) {
      s.key.position.copy(camera.position).add(new THREE.Vector3(0.15, 0.25, 0))
      s.key.target.position.copy(target)
    }
  }

  private frame() {
    if (this.tween) {
      const t = Math.min(1, (performance.now() - this.tween.start) / this.tween.duration)
      const e = t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2
      this.camera.position.lerpVectors(this.tween.from, this.tween.to, e)
      this.controls.target.lerpVectors(this.tween.fromTarget, this.tween.toTarget, e)
      if (t >= 1) this.tween = undefined
    }
    this.controls.update()
    this.syncLights(this.camera, this.controls.target)

    const r = this.renderer
    const size = r.getSize(new THREE.Vector2())
    const { x: w, y: h } = size
    r.setScissorTest(false)
    r.setViewport(0, 0, w, h)
    r.clear()
    if (this.mode === 'side') {
      const half = Math.floor(w / 2)
      this.camera.aspect = half / h
      this.camera.updateProjectionMatrix()
      r.setScissorTest(true)
      r.setViewport(0, 0, half, h)
      r.setScissor(0, 0, half, h)
      r.render(this.before.scene, this.camera)
      r.setViewport(half, 0, w - half, h)
      r.setScissor(half, 0, w - half, h)
      r.render(this.after.scene, this.camera)
      r.setScissorTest(false)
    } else {
      this.camera.aspect = w / h
      this.camera.updateProjectionMatrix()
      if (this.mode === 'curtain') {
        const sx = Math.round(w * this.split)
        r.setScissorTest(true)
        r.setScissor(0, 0, sx, h)
        r.render(this.before.scene, this.camera)
        r.setScissor(sx, 0, w - sx, h)
        r.render(this.after.scene, this.camera)
        r.setScissorTest(false)
      } else {
        r.render(this.after.scene, this.camera)
      }
    }
    this.onFrame?.()
  }

  /** Renders one standard view of the original or edited head into a canvas (for the 6-view sheet). */
  renderView(view: ViewName, which: 'before' | 'after', size: number, zoom: Zoom = 'face'): HTMLCanvasElement {
    const { target, position } = this.framing(view, zoom)
    const cam = new THREE.PerspectiveCamera(FOV, 1, 0.01, 10)
    cam.position.copy(position)
    cam.lookAt(target)
    const rt = new THREE.WebGLRenderTarget(size, size, { samples: 4, colorSpace: THREE.SRGBColorSpace })
    const prevTarget = this.renderer.getRenderTarget()
    const scene = which === 'before' ? this.before.scene : this.after.scene
    const heat = this.heatmap
    if (heat) this.meshAfter.material = this.skinAfter
    const lines = this.measureGroup.visible
    this.measureGroup.visible = false
    this.syncLights(cam, target)
    this.renderer.setRenderTarget(rt)
    this.renderer.setClearColor(0x0d1117, 1)
    this.renderer.clear()
    this.renderer.render(scene, cam)
    const pixels = new Uint8Array(size * size * 4)
    this.renderer.readRenderTargetPixels(rt, 0, 0, size, size, pixels)
    this.renderer.setRenderTarget(prevTarget)
    this.renderer.setClearColor(0x000000, 0)
    this.measureGroup.visible = lines
    if (heat) this.meshAfter.material = this.heatMat
    rt.dispose()

    const canvas = document.createElement('canvas')
    canvas.width = size
    canvas.height = size
    const ctx = canvas.getContext('2d')!
    const img = ctx.createImageData(size, size)
    for (let y = 0; y < size; y++)
      img.data.set(pixels.subarray((size - 1 - y) * size * 4, (size - y) * size * 4), y * size * 4)
    ctx.putImageData(img, 0, 0)
    return canvas
  }

  async exportEditedGlb(): Promise<ArrayBuffer> {
    const mesh = new THREE.Mesh(this.geomAfter, this.skinAfter)
    const result = await new GLTFExporter().parseAsync(mesh, { binary: true })
    return result as ArrayBuffer
  }

  snapshot(): string {
    return this.renderer.domElement.toDataURL('image/png')
  }

  dispose() {
    this.renderer.setAnimationLoop(null)
    this.resizeObserver.disconnect()
    this.controls.dispose()
    this.texture?.dispose()
    this.geomBefore.dispose()
    this.geomAfter.dispose()
    this.renderer.dispose()
    this.renderer.domElement.remove()
  }
}
