import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import {
  evaluateSpeechVisemes,
  OculusVisemeName,
  SpeechSyncFrame,
} from './speechVisemes';

export type OperatorMood = 'neutral' | 'happy' | 'sad' | 'curious';
export type OperatorActivity = 'typing' | 'mouse' | 'speaking' | 'reading';

export interface ActiveKeystrokeEvent {
  active: boolean;
  /** 0..55 = keycaps InstancedMesh index, 58 = spacebar, 59 = enter */
  keyIndex: number;
  pressDepth: number;
  side: 'left' | 'right';
  finger: FingerName;
}

export interface OperatorBehaviorInput {
  mood: OperatorMood;
  isSpeaking: boolean;
  speechIntensity?: number;
  headTiltRoll?: number;
  nodImpulse?: number;
  activity?: OperatorActivity;
  spokenText?: string;
  speechTimeSec?: number;
  mouseOffsetX?: number;
  mouseOffsetZ?: number;
  mouseClicking?: boolean;
  mouseScrolling?: boolean;
  /** Optional world-space position of the key currently being depressed */
  activeKeyWorldPos?: THREE.Vector3;
  /** Unified synchronized speech frame shared across audio, face, and hologram text */
  speechFrame?: SpeechSyncFrame;
}

export interface RealisticOperatorRig {
  root: THREE.Group;
  updateGazeAndBlink: (
    gazeTargetWorld: THREE.Vector3,
    elapsed: number,
    delta: number,
    behavior?: OperatorBehaviorInput
  ) => void;
  getEyeWorldPositions: (
    outLeft: THREE.Vector3,
    outRight: THREE.Vector3,
    outCenter: THREE.Vector3
  ) => void;
  getActiveKeystroke: () => ActiveKeystrokeEvent;
  getActiveWordIndex: () => number;
  isLoaded: () => boolean;
  dispose: () => void;
}

type FingerName = 'Thumb' | 'Index' | 'Middle' | 'Ring' | 'Pinky';
const FINGERS: FingerName[] = ['Thumb', 'Index', 'Middle', 'Ring', 'Pinky'];

const OCULUS_VISEMES: OculusVisemeName[] = [
  'viseme_sil',
  'viseme_PP',
  'viseme_FF',
  'viseme_TH',
  'viseme_DD',
  'viseme_kk',
  'viseme_CH',
  'viseme_SS',
  'viseme_nn',
  'viseme_RR',
  'viseme_aa',
  'viseme_E',
  'viseme_I',
  'viseme_O',
  'viseme_U',
];

interface KeystrokeSpec {
  side: 'left' | 'right';
  finger: FingerName;
  keyIndex: number;
  wristDx: number;
  wristDz: number;
  fingerYaw: number;
}

// Realistic 10-finger touch-typing sequence mapped to keyboard layout
// Indices match keyboard InstancedMesh (0..55), 58=spacebar, 59=enter
const TYPING_PATTERN: KeystrokeSpec[] = [
  { side: 'left', finger: 'Index', keyIndex: 29, wristDx: 0.008, wristDz: -0.006, fingerYaw: 0.05 },
  { side: 'right', finger: 'Middle', keyIndex: 21, wristDx: -0.006, wristDz: -0.012, fingerYaw: -0.02 },
  { side: 'left', finger: 'Middle', keyIndex: 15, wristDx: 0.0, wristDz: -0.01, fingerYaw: 0.0 },
  { side: 'right', finger: 'Index', keyIndex: 32, wristDx: -0.012, wristDz: 0.0, fingerYaw: -0.04 },
  { side: 'left', finger: 'Ring', keyIndex: 27, wristDx: -0.008, wristDz: 0.004, fingerYaw: -0.03 },
  { side: 'right', finger: 'Thumb', keyIndex: 58, wristDx: -0.018, wristDz: 0.012, fingerYaw: 0.06 },
  { side: 'right', finger: 'Index', keyIndex: 19, wristDx: -0.008, wristDz: -0.01, fingerYaw: 0.03 },
  { side: 'left', finger: 'Index', keyIndex: 17, wristDx: 0.01, wristDz: -0.012, fingerYaw: 0.04 },
  { side: 'right', finger: 'Ring', keyIndex: 34, wristDx: 0.008, wristDz: 0.002, fingerYaw: 0.03 },
  { side: 'left', finger: 'Pinky', keyIndex: 26, wristDx: -0.014, wristDz: 0.006, fingerYaw: -0.05 },
  { side: 'right', finger: 'Middle', keyIndex: 33, wristDx: 0.0, wristDz: 0.002, fingerYaw: 0.0 },
  { side: 'left', finger: 'Thumb', keyIndex: 58, wristDx: 0.016, wristDz: 0.012, fingerYaw: -0.05 },
  { side: 'left', finger: 'Middle', keyIndex: 28, wristDx: 0.0, wristDz: 0.002, fingerYaw: 0.0 },
  { side: 'right', finger: 'Pinky', keyIndex: 35, wristDx: 0.014, wristDz: 0.004, fingerYaw: 0.05 },
  { side: 'left', finger: 'Index', keyIndex: 41, wristDx: 0.006, wristDz: 0.014, fingerYaw: 0.04 },
  { side: 'right', finger: 'Index', keyIndex: 44, wristDx: -0.008, wristDz: 0.014, fingerYaw: -0.04 },
  { side: 'left', finger: 'Ring', keyIndex: 14, wristDx: -0.006, wristDz: -0.012, fingerYaw: -0.02 },
  { side: 'right', finger: 'Pinky', keyIndex: 59, wristDx: 0.022, wristDz: 0.0, fingerYaw: 0.08 },
];

// Reusable scratch math objects (zero per-frame GC allocation)
const _worldX = new THREE.Vector3(1, 0, 0);
const _worldY = new THREE.Vector3(0, 1, 0);
const _worldZ = new THREE.Vector3(0, 0, 1);
const _tmpHeadWorld = new THREE.Vector3();
const _tmpEuler = new THREE.Euler();
const _tmpQuat = new THREE.Quaternion();
const _parentWorldQuat = new THREE.Quaternion();
const _curWorldQuat = new THREE.Quaternion();
const _axisQuat = new THREE.Quaternion();

const _pUpper = new THREE.Vector3();
const _pLower = new THREE.Vector3();
const _pHand = new THREE.Vector3();
const _toTarget = new THREE.Vector3();
const _ikDir = new THREE.Vector3();
const _toPole = new THREE.Vector3();
const _bendDir = new THREE.Vector3();
const _elbowWorld = new THREE.Vector3();
const _upperDir = new THREE.Vector3();
const _lowerDir = new THREE.Vector3();
const _armRefZ = new THREE.Vector3(0, -0.3, 1).normalize();
const _palmDown = new THREE.Vector3(0, -1, 0);
const _kbPalmLeft = new THREE.Vector3(0.09, -0.994, 0.05).normalize();
const _kbPalmRight = new THREE.Vector3(-0.09, -0.994, 0.05).normalize();
const _mousePalmRight = new THREE.Vector3(-0.11, -0.992, 0.04).normalize();
const _yAxis = new THREE.Vector3();
const _xAxis = new THREE.Vector3();
const _zAxis = new THREE.Vector3();
const _basisMat = new THREE.Matrix4();
const _aimWorldQ = new THREE.Quaternion();
const _aimParentQ = new THREE.Quaternion();

const _leftWristTarget = new THREE.Vector3();
const _leftPoleTarget = new THREE.Vector3();
const _leftFingerFwd = new THREE.Vector3();
const _leftPalmNormal = new THREE.Vector3();

const _rightWristTarget = new THREE.Vector3();
const _rightPoleTarget = new THREE.Vector3();
const _rightFingerFwd = new THREE.Vector3();
const _rightPalmNormal = new THREE.Vector3();

const _kbWristLeft = new THREE.Vector3(-0.184, 0.056, 0.574);
const _kbPoleLeft = new THREE.Vector3(-0.34, 0.02, 0.78);
const _kbFwdLeft = new THREE.Vector3(0.05, 0.16, -0.985).normalize();

const _kbWristRight = new THREE.Vector3(-0.008, 0.056, 0.574);
const _kbPoleRight = new THREE.Vector3(0.28, 0.02, 0.78);
const _kbFwdRight = new THREE.Vector3(-0.05, 0.16, -0.985).normalize();

const _mouseWristRight = new THREE.Vector3(0.304, 0.052, 0.568);
const _mousePoleRight = new THREE.Vector3(0.39, 0.02, 0.78);
const _mouseFwdRight = new THREE.Vector3(-0.02, 0.22, -0.975).normalize();

const _speakWristLeft = new THREE.Vector3(-0.22, 0.062, 0.585);
const _speakWristRight = new THREE.Vector3(0.16, 0.115, 0.58);
const _speakFwdRight = new THREE.Vector3(-0.14, 0.48, -0.86).normalize();
const _speakPalmRight = new THREE.Vector3(-0.35, -0.92, 0.14).normalize();

const _headWorldQ = new THREE.Quaternion();
const _headInvQ = new THREE.Quaternion();
const _eyeLocalQ = new THREE.Quaternion();
const _eyeLocalEuler = new THREE.Euler(0, 0, 0, 'YXZ');

function rotateBoneAroundWorldAxis(
  bone: THREE.Object3D | undefined,
  worldAxis: THREE.Vector3,
  angleRad: number
) {
  if (!bone) return;
  bone.updateWorldMatrix(true, false);
  if (bone.parent) {
    bone.parent.getWorldQuaternion(_parentWorldQuat);
  } else {
    _parentWorldQuat.identity();
  }
  _axisQuat.setFromAxisAngle(worldAxis, angleRad);
  bone.getWorldQuaternion(_curWorldQuat);
  _curWorldQuat.premultiply(_axisQuat);
  bone.quaternion.copy(_parentWorldQuat.invert().multiply(_curWorldQuat));
}

function aimBoneY(
  bone: THREE.Object3D,
  dirWorld: THREE.Vector3,
  refZWorld: THREE.Vector3
) {
  bone.parent?.updateWorldMatrix(true, false);
  if (bone.parent) {
    bone.parent.getWorldQuaternion(_aimParentQ);
  } else {
    _aimParentQ.identity();
  }
  _yAxis.copy(dirWorld).normalize();
  _xAxis.crossVectors(_yAxis, refZWorld);
  if (_xAxis.lengthSq() < 1e-6) {
    _xAxis.set(1, 0, 0);
  }
  _xAxis.normalize();
  _zAxis.crossVectors(_xAxis, _yAxis).normalize();
  _basisMat.makeBasis(_xAxis, _yAxis, _zAxis);
  _aimWorldQ.setFromRotationMatrix(_basisMat);
  bone.quaternion.copy(_aimParentQ.invert().multiply(_aimWorldQ));
  bone.updateWorldMatrix(true, false);
}

function solveTwoBoneArmIK(
  upper: THREE.Object3D | undefined,
  lower: THREE.Object3D | undefined,
  hand: THREE.Object3D | undefined,
  targetWristWorld: THREE.Vector3,
  poleWorld: THREE.Vector3,
  palmNormalWorld: THREE.Vector3,
  fingerForwardWorld: THREE.Vector3
) {
  if (!upper || !lower || !hand) return;
  upper.parent?.updateWorldMatrix(true, false);
  upper.getWorldPosition(_pUpper);
  lower.getWorldPosition(_pLower);
  hand.getWorldPosition(_pHand);

  const L1 = _pUpper.distanceTo(_pLower);
  const L2 = _pLower.distanceTo(_pHand);
  if (L1 < 0.01 || L2 < 0.01) return;

  _toTarget.subVectors(targetWristWorld, _pUpper);
  const d = THREE.MathUtils.clamp(
    _toTarget.length(),
    Math.abs(L1 - L2) + 0.01,
    L1 + L2 - 0.005
  );
  _ikDir.copy(_toTarget).normalize();

  const cosAlpha = THREE.MathUtils.clamp(
    (L1 * L1 + d * d - L2 * L2) / (2 * L1 * d),
    -1,
    1
  );
  const sinAlpha = Math.sqrt(Math.max(0, 1 - cosAlpha * cosAlpha));

  _toPole.subVectors(poleWorld, _pUpper);
  _bendDir.copy(_toPole).addScaledVector(_ikDir, -_toPole.dot(_ikDir));
  if (_bendDir.lengthSq() < 1e-6) {
    _bendDir.set(0, -1, 0);
  }
  _bendDir.normalize();

  _elbowWorld
    .copy(_pUpper)
    .addScaledVector(_ikDir, L1 * cosAlpha)
    .addScaledVector(_bendDir, L1 * sinAlpha);

  _upperDir.subVectors(_elbowWorld, _pUpper).normalize();
  _lowerDir.subVectors(targetWristWorld, _elbowWorld).normalize();

  aimBoneY(upper, _upperDir, _armRefZ);
  aimBoneY(lower, _lowerDir, palmNormalWorld);
  aimBoneY(hand, fingerForwardWorld, palmNormalWorld);
}

function disposeObjectTree(root: THREE.Object3D) {
  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (mesh.isMesh) {
      mesh.geometry?.dispose();
      const mats = Array.isArray(mesh.material)
        ? mesh.material
        : [mesh.material];
      for (let i = 0; i < mats.length; i++) {
        const mat = mats[i] as THREE.MeshStandardMaterial | undefined;
        if (!mat) continue;
        mat.map?.dispose();
        mat.normalMap?.dispose();
        mat.roughnessMap?.dispose();
        mat.metalnessMap?.dispose();
        mat.emissiveMap?.dispose();
        mat.aoMap?.dispose();
        mat.dispose();
      }
    }
  });
}

interface FingerBones {
  b1?: THREE.Object3D;
  b2?: THREE.Object3D;
  b3?: THREE.Object3D;
  baseQ1: THREE.Quaternion;
  baseQ2: THREE.Quaternion;
  baseQ3: THREE.Quaternion;
  curCurl: number;
  curYaw: number;
}

function createContouredPadGeometry(
  targetWidth: number,
  targetLength: number,
  targetThickness: number,
  cornerRadius: number,
  bevelThickness = 0.006,
  bevelSize = 0.008
): THREE.ExtrudeGeometry {
  const w = Math.max(0.02, targetWidth - bevelSize * 2);
  const h = Math.max(0.02, targetLength - bevelSize * 2);
  const r = Math.min(cornerRadius, w * 0.45, h * 0.45);
  const hw = w * 0.5;
  const hh = h * 0.5;

  const shape = new THREE.Shape();
  shape.moveTo(-hw + r, -hh);
  shape.lineTo(hw - r, -hh);
  shape.quadraticCurveTo(hw, -hh, hw, -hh + r);
  shape.lineTo(hw, hh - r);
  shape.quadraticCurveTo(hw, hh, hw - r, hh);
  shape.lineTo(-hw + r, hh);
  shape.quadraticCurveTo(-hw, hh, -hw, hh - r);
  shape.lineTo(-hw, -hh + r);
  shape.quadraticCurveTo(-hw, -hh, -hw + r, -hh);

  const innerDepth = Math.max(0.004, targetThickness - bevelThickness * 2);
  const geo = new THREE.ExtrudeGeometry(shape, {
    depth: innerDepth,
    bevelEnabled: true,
    bevelSegments: 2,
    steps: 1,
    bevelSize,
    bevelThickness,
    curveSegments: 8,
  });
  geo.center();
  return geo;
}

/**
 * Loads the realistic full-body 3D operator (`/models/operator.glb`), seats her
 * cleanly on the ergonomic chair with feet flush on the floor, drives full 2-bone
 * arm IK + independent 10-finger typing & mouse control, and animates head/eyes,
 * natural Duchenne smile, and word-synchronized phoneme/viseme lip-sync.
 */
export function createRealisticOperator(
  isSoftwareGl: boolean,
  onProgress?: (percent: number) => void,
  onLoaded?: () => void
): RealisticOperatorRig {
  const root = new THREE.Group();
  root.position.set(0, 0, 0);

  const chairDisposables: Array<{ dispose: () => void }> = [];

  const chairFabricMat = new THREE.MeshStandardMaterial({
    color: 0x1d2530,
    roughness: 0.72,
    metalness: 0.14,
  });
  const chairMetalMat = new THREE.MeshStandardMaterial({
    color: 0xc8d2dc,
    roughness: 0.28,
    metalness: 0.86,
  });
  chairDisposables.push(chairFabricMat, chairMetalMat);

  // =========================================================================
  // 1. ERGONOMIC STUDIO CHAIR (Grounded at y = -0.74, contoured under pelvis)
  // =========================================================================
  const chairGroup = new THREE.Group();
  chairGroup.position.set(0, 0, 0.81);
  root.add(chairGroup);

  const seatGeo = createContouredPadGeometry(0.46, 0.41, 0.056, 0.065, 0.007, 0.01);
  seatGeo.rotateX(-Math.PI / 2);
  const seatCushion = new THREE.Mesh(seatGeo, chairFabricMat);
  // Top surface sits strictly at y = -0.2425 (flush tangent to buttocks/thighs at -0.2420)
  seatCushion.position.set(0, -0.2705, -0.02);
  seatCushion.castShadow = !isSoftwareGl;
  seatCushion.receiveShadow = !isSoftwareGl;
  chairGroup.add(seatCushion);
  chairDisposables.push(seatGeo);

  const cylGeo = new THREE.CylinderGeometry(0.026, 0.03, 0.435, 20);
  const gasCylinder = new THREE.Mesh(cylGeo, chairMetalMat);
  gasCylinder.position.set(0, -0.505, 0.02);
  chairGroup.add(gasCylinder);
  chairDisposables.push(cylGeo);

  const seatMechGeo = new THREE.BoxGeometry(0.085, 0.028, 0.22);
  const seatMechanism = new THREE.Mesh(seatMechGeo, chairMetalMat);
  seatMechanism.position.set(0, -0.296, 0.068);
  chairGroup.add(seatMechanism);
  chairDisposables.push(seatMechGeo);

  const legArmGeo = new THREE.BoxGeometry(0.032, 0.022, 0.26);
  const wheelGeo = new THREE.CylinderGeometry(0.022, 0.022, 0.018, 16);
  chairDisposables.push(legArmGeo, wheelGeo);

  for (let i = 0; i < 5; i++) {
    const a = (i / 5) * Math.PI * 2;
    const arm = new THREE.Mesh(legArmGeo, chairMetalMat);
    arm.position.set(Math.sin(a) * 0.13, -0.71, 0.02 + Math.cos(a) * 0.13);
    arm.rotation.y = a;
    chairGroup.add(arm);

    const wheel = new THREE.Mesh(wheelGeo, chairFabricMat);
    wheel.rotation.z = Math.PI / 2;
    wheel.position.set(Math.sin(a) * 0.25, -0.72, 0.02 + Math.cos(a) * 0.25);
    chairGroup.add(wheel);
  }

  const spineBarGeo = new THREE.BoxGeometry(0.056, 0.34, 0.028);
  const spineBar = new THREE.Mesh(spineBarGeo, chairMetalMat);
  spineBar.position.set(0, -0.1, 0.18);
  spineBar.rotation.x = 0.045;
  chairGroup.add(spineBar);
  chairDisposables.push(spineBarGeo);

  // Mid-back contoured lumbar/thoracic backrest stopping cleanly below ponytail height (y <= +0.195)
  const backrestGeo = createContouredPadGeometry(0.4, 0.34, 0.044, 0.055, 0.006, 0.008);
  const backrest = new THREE.Mesh(backrestGeo, chairFabricMat);
  backrest.position.set(0, 0.025, 0.148);
  backrest.rotation.x = 0.045;
  backrest.castShadow = !isSoftwareGl;
  backrest.receiveShadow = !isSoftwareGl;
  chairGroup.add(backrest);
  chairDisposables.push(backrestGeo);

  const armOutriggerGeo = new THREE.BoxGeometry(0.11, 0.024, 0.032);
  const armStemGeo = new THREE.BoxGeometry(0.024, 0.2, 0.032);
  const armPadGeo = createContouredPadGeometry(0.064, 0.22, 0.022, 0.018, 0.004, 0.005);
  armPadGeo.rotateX(-Math.PI / 2);
  chairDisposables.push(armOutriggerGeo, armStemGeo, armPadGeo);
  [-1, 1].forEach((sideSign) => {
    const ax = sideSign * 0.285;
    const outrigger = new THREE.Mesh(armOutriggerGeo, chairMetalMat);
    outrigger.position.set(sideSign * 0.23, -0.282, -0.01);
    chairGroup.add(outrigger);

    const stem = new THREE.Mesh(armStemGeo, chairMetalMat);
    stem.position.set(ax, -0.185, -0.01);
    chairGroup.add(stem);

    const pad = new THREE.Mesh(armPadGeo, chairFabricMat);
    pad.position.set(ax, -0.085, -0.03);
    pad.castShadow = !isSoftwareGl;
    chairGroup.add(pad);
  });

  // =========================================================================
  // 2. LOADED GLB CHARACTER STATE & ANCHORS
  // =========================================================================
  const modelWrapper = new THREE.Group();
  // Calibrated seated root so buttocks/thighs sit tangent on cushion (top y = -0.2425) & soles flush on rug (y = -0.736)
  modelWrapper.position.set(0, -1.145, 0.84);
  modelWrapper.rotation.y = Math.PI;
  root.add(modelWrapper);

  let disposed = false;
  let loadedModelRoot: THREE.Object3D | null = null;

  let spine1Bone: THREE.Object3D | undefined;
  let spine2Bone: THREE.Object3D | undefined;
  let neckBone: THREE.Object3D | undefined;
  let headBone: THREE.Object3D | undefined;
  let leftEyeBone: THREE.Object3D | undefined;
  let rightEyeBone: THREE.Object3D | undefined;
  let leftShoulderBone: THREE.Object3D | undefined;
  let rightShoulderBone: THREE.Object3D | undefined;
  let leftArmBone: THREE.Object3D | undefined;
  let leftForeArmBone: THREE.Object3D | undefined;
  let leftHandBone: THREE.Object3D | undefined;
  let rightArmBone: THREE.Object3D | undefined;
  let rightForeArmBone: THREE.Object3D | undefined;
  let rightHandBone: THREE.Object3D | undefined;

  const baseSpine1Quat = new THREE.Quaternion();
  const baseSpine2Quat = new THREE.Quaternion();
  const baseNeckQuat = new THREE.Quaternion();
  const baseHeadQuat = new THREE.Quaternion();
  const baseLeftShoulderQuat = new THREE.Quaternion();
  const baseRightShoulderQuat = new THREE.Quaternion();

  const leftFingers = {} as Record<FingerName, FingerBones>;
  const rightFingers = {} as Record<FingerName, FingerBones>;

  const leftPupilAnchor = new THREE.Object3D();
  const rightPupilAnchor = new THREE.Object3D();
  const fallbackLeftEye = new THREE.Vector3(-0.034, 0.467, 0.78);
  const fallbackRightEye = new THREE.Vector3(0.034, 0.467, 0.78);

  const morphMeshes: Array<{
    mesh: THREE.Mesh;
    dict: Record<string, number>;
  }> = [];

  // Smooth expression & viseme state
  let currentHeadYaw = 0;
  let currentHeadPitch = 0;
  let currentHeadRoll = 0;
  let happyWeight = 0;
  let sadWeight = 0;
  let curiousWeight = 0;
  let speechWeight = 0;

  // Smooth animation state blends
  let typingBlend = 1;
  let mouseBlend = 0;
  let gestureBlend = 0;
  let leftWristShiftX = 0;
  let leftWristShiftZ = 0;
  let rightWristShiftX = 0;
  let rightWristShiftZ = 0;
  let currentMouseOffsetX = 0;
  let currentMouseOffsetZ = 0;

  // Smooth viseme channels
  const smoothedVisemes: Record<OculusVisemeName, number> = {
    viseme_sil: 1,
    viseme_PP: 0,
    viseme_FF: 0,
    viseme_TH: 0,
    viseme_DD: 0,
    viseme_kk: 0,
    viseme_CH: 0,
    viseme_SS: 0,
    viseme_nn: 0,
    viseme_RR: 0,
    viseme_aa: 0,
    viseme_E: 0,
    viseme_I: 0,
    viseme_O: 0,
    viseme_U: 0,
  };
  let smoothedJawOpen = 0;
  let smoothedMouthFunnel = 0;
  let smoothedMouthPucker = 0;
  let smoothedMouthClose = 0;
  let smoothedMouthStretch = 0;
  let smoothedMouthUpperUp = 0;
  let smoothedMouthLowerDown = 0;
  let smoothedMouthPress = 0;
  let activeWordIdx = -1;

  const activeKeystroke: ActiveKeystrokeEvent = {
    active: false,
    keyIndex: 0,
    pressDepth: 0,
    side: 'left',
    finger: 'Index',
  };

  const loader = new GLTFLoader();
  loader.load(
    '/models/operator.glb',
    (gltf) => {
      if (disposed) {
        disposeObjectTree(gltf.scene);
        return;
      }

      const avatar = gltf.scene;
      loadedModelRoot = avatar;
      modelWrapper.add(avatar);

      const boneMap = new Map<string, THREE.Object3D>();
      avatar.traverse((obj) => {
        if (obj.name) {
          boneMap.set(obj.name, obj);
        }

        // Hide glasses so the realistic eyes & tracking ray stay 100% clear
        if (obj.name === 'Wolf3D_Glasses') {
          obj.visible = false;
        }

        const mesh = obj as THREE.Mesh;
        if (mesh.isMesh) {
          const isMainSilhouette =
            obj.name === 'Wolf3D_Head' ||
            obj.name === 'Wolf3D_Outfit_Top' ||
            obj.name === 'Wolf3D_Outfit_Bottom' ||
            obj.name === 'Wolf3D_Hair';
          mesh.castShadow = !isSoftwareGl && isMainSilhouette;
          mesh.receiveShadow = !isSoftwareGl;
          mesh.frustumCulled = false;

          if (
            mesh.morphTargetDictionary &&
            mesh.morphTargetInfluences &&
            (obj.name === 'Wolf3D_Head' ||
              obj.name === 'Wolf3D_Teeth' ||
              obj.name === 'EyeLeft' ||
              obj.name === 'EyeRight')
          ) {
            morphMeshes.push({
              mesh,
              dict: mesh.morphTargetDictionary,
            });
          }
        }
      });

      const spine = boneMap.get('Spine');
      spine1Bone = boneMap.get('Spine1');
      spine2Bone = boneMap.get('Spine2');
      neckBone = boneMap.get('Neck');
      headBone = boneMap.get('Head');
      leftEyeBone = boneMap.get('LeftEye');
      rightEyeBone = boneMap.get('RightEye');
      leftShoulderBone = boneMap.get('LeftShoulder');
      rightShoulderBone = boneMap.get('RightShoulder');
      leftArmBone = boneMap.get('LeftArm');
      leftForeArmBone = boneMap.get('LeftForeArm');
      leftHandBone = boneMap.get('LeftHand');
      rightArmBone = boneMap.get('RightArm');
      rightForeArmBone = boneMap.get('RightForeArm');
      rightHandBone = boneMap.get('RightHand');

      // Ergonomic seated spine alignment
      rotateBoneAroundWorldAxis(spine, _worldX, 0.045);
      rotateBoneAroundWorldAxis(spine1Bone, _worldX, 0.03);
      rotateBoneAroundWorldAxis(spine2Bone, _worldX, 0.025);
      rotateBoneAroundWorldAxis(neckBone, _worldX, -0.075);

      // Relax shoulders slightly downward
      rotateBoneAroundWorldAxis(leftShoulderBone, _worldZ, -0.04);
      rotateBoneAroundWorldAxis(rightShoulderBone, _worldZ, 0.04);

      // Thighs level along seat cushion, shins vertical, soles flush on rug (y = -0.736)
      rotateBoneAroundWorldAxis(
        boneMap.get('LeftUpLeg'),
        _worldX,
        Math.PI * 0.495
      );
      rotateBoneAroundWorldAxis(
        boneMap.get('RightUpLeg'),
        _worldX,
        Math.PI * 0.495
      );
      rotateBoneAroundWorldAxis(boneMap.get('LeftUpLeg'), _worldY, 0.05);
      rotateBoneAroundWorldAxis(boneMap.get('RightUpLeg'), _worldY, -0.05);

      rotateBoneAroundWorldAxis(
        boneMap.get('LeftLeg'),
        _worldX,
        -Math.PI * 0.495
      );
      rotateBoneAroundWorldAxis(
        boneMap.get('RightLeg'),
        _worldX,
        -Math.PI * 0.495
      );
      rotateBoneAroundWorldAxis(boneMap.get('LeftFoot'), _worldX, 0.11);
      rotateBoneAroundWorldAxis(boneMap.get('RightFoot'), _worldX, 0.11);
      rotateBoneAroundWorldAxis(boneMap.get('LeftToeBase'), _worldX, -0.09);
      rotateBoneAroundWorldAxis(boneMap.get('RightToeBase'), _worldX, -0.09);

      // Initial IK placement over mechanical keyboard home row
      solveTwoBoneArmIK(
        leftArmBone,
        leftForeArmBone,
        leftHandBone,
        _kbWristLeft,
        _kbPoleLeft,
        _kbPalmLeft,
        _kbFwdLeft
      );
      solveTwoBoneArmIK(
        rightArmBone,
        rightForeArmBone,
        rightHandBone,
        _kbWristRight,
        _kbPoleRight,
        _kbPalmRight,
        _kbFwdRight
      );

      // Capture all 10 finger phalange bones & neutral bind rotations
      for (const f of FINGERS) {
        const lb1 = boneMap.get(`LeftHand${f}1`);
        const lb2 = boneMap.get(`LeftHand${f}2`);
        const lb3 = boneMap.get(`LeftHand${f}3`);
        leftFingers[f] = {
          b1: lb1,
          b2: lb2,
          b3: lb3,
          baseQ1: lb1 ? lb1.quaternion.clone() : new THREE.Quaternion(),
          baseQ2: lb2 ? lb2.quaternion.clone() : new THREE.Quaternion(),
          baseQ3: lb3 ? lb3.quaternion.clone() : new THREE.Quaternion(),
          curCurl: 0,
          curYaw: 0,
        };

        const rb1 = boneMap.get(`RightHand${f}1`);
        const rb2 = boneMap.get(`RightHand${f}2`);
        const rb3 = boneMap.get(`RightHand${f}3`);
        rightFingers[f] = {
          b1: rb1,
          b2: rb2,
          b3: rb3,
          baseQ1: rb1 ? rb1.quaternion.clone() : new THREE.Quaternion(),
          baseQ2: rb2 ? rb2.quaternion.clone() : new THREE.Quaternion(),
          baseQ3: rb3 ? rb3.quaternion.clone() : new THREE.Quaternion(),
          curCurl: 0,
          curYaw: 0,
        };
      }

      if (spine1Bone) baseSpine1Quat.copy(spine1Bone.quaternion);
      if (spine2Bone) baseSpine2Quat.copy(spine2Bone.quaternion);
      if (neckBone) baseNeckQuat.copy(neckBone.quaternion);
      if (headBone) baseHeadQuat.copy(headBone.quaternion);
      if (leftShoulderBone) baseLeftShoulderQuat.copy(leftShoulderBone.quaternion);
      if (rightShoulderBone) baseRightShoulderQuat.copy(rightShoulderBone.quaternion);

      if (leftEyeBone) {
        leftPupilAnchor.position.set(0, 0, 0.014);
        leftEyeBone.add(leftPupilAnchor);
      }
      if (rightEyeBone) {
        rightPupilAnchor.position.set(0, 0, 0.014);
        rightEyeBone.add(rightPupilAnchor);
      }

      modelWrapper.updateMatrixWorld(true);
      onProgress?.(100);
      onLoaded?.();
    },
    (xhr) => {
      if (xhr.lengthComputable && xhr.total > 0) {
        const pct = Math.min(95, Math.round((xhr.loaded / xhr.total) * 95));
        onProgress?.(pct);
      }
    },
    (err) => {
      console.error('Failed to load /models/operator.glb:', err);
      onProgress?.(100);
      onLoaded?.();
    }
  );

  const applyMorphWeight = (name: string, weight: number) => {
    const clamped = THREE.MathUtils.clamp(weight, 0, 1);
    for (let i = 0; i < morphMeshes.length; i++) {
      const entry = morphMeshes[i];
      const idx = entry.dict[name];
      if (typeof idx === 'number' && entry.mesh.morphTargetInfluences) {
        entry.mesh.morphTargetInfluences[idx] = clamped;
      }
    }
  };

  const applyFingerPose = (
    fb: FingerBones | undefined,
    targetCurl: number,
    targetYaw: number,
    delta: number,
    speed = 24
  ) => {
    if (!fb || !fb.b1) return;
    fb.curCurl = THREE.MathUtils.damp(fb.curCurl, targetCurl, speed, delta);
    fb.curYaw = THREE.MathUtils.damp(fb.curYaw, targetYaw, speed, delta);

    _tmpEuler.set(fb.curCurl * 0.72, 0, fb.curYaw);
    _tmpQuat.setFromEuler(_tmpEuler);
    fb.b1.quaternion.copy(fb.baseQ1).multiply(_tmpQuat);

    if (fb.b2) {
      _tmpEuler.set(fb.curCurl * 0.62, 0, 0);
      _tmpQuat.setFromEuler(_tmpEuler);
      fb.b2.quaternion.copy(fb.baseQ2).multiply(_tmpQuat);
    }
    if (fb.b3) {
      _tmpEuler.set(fb.curCurl * 0.35, 0, 0);
      _tmpQuat.setFromEuler(_tmpEuler);
      fb.b3.quaternion.copy(fb.baseQ3).multiply(_tmpQuat);
    }
  };

  const updateGazeAndBlink = (
    gazeTargetWorld: THREE.Vector3,
    elapsed: number,
    delta: number,
    behavior?: OperatorBehaviorInput
  ) => {
    if (!loadedModelRoot || !headBone) return;

    const mood: OperatorMood = behavior?.mood ?? 'neutral';
    const isSpeaking = behavior?.isSpeaking ?? false;
    const speechIntensity = behavior?.speechIntensity ?? 0.85;
    const activity: OperatorActivity =
      behavior?.activity ?? (isSpeaking ? 'speaking' : 'typing');

    happyWeight = THREE.MathUtils.damp(
      happyWeight,
      mood === 'happy' ? 1 : 0,
      5.2,
      delta
    );
    sadWeight = THREE.MathUtils.damp(
      sadWeight,
      mood === 'sad' ? 1 : 0,
      5.2,
      delta
    );
    curiousWeight = THREE.MathUtils.damp(
      curiousWeight,
      mood === 'curious' ? 1 : 0,
      5.2,
      delta
    );
    speechWeight = THREE.MathUtils.damp(
      speechWeight,
      isSpeaking ? speechIntensity : 0,
      10.0,
      delta
    );

    // 1. Blend Activity State Weights Smoothly (Typing / Mouse / Speaking / Reading)
    const targetTyping = activity === 'typing' ? 1 : 0;
    const targetMouse =
      activity === 'mouse' || activity === 'reading' ? 1 : 0;
    const targetGesture = activity === 'speaking' ? 1 : 0;

    typingBlend = THREE.MathUtils.damp(typingBlend, targetTyping, 6.2, delta);
    mouseBlend = THREE.MathUtils.damp(mouseBlend, targetMouse, 6.2, delta);
    gestureBlend = THREE.MathUtils.damp(gestureBlend, targetGesture, 5.4, delta);

    // 2. Spine, Neck & Head Tracking + Natural Conversational Motion
    headBone.getWorldPosition(_tmpHeadWorld);
    const hdx = gazeTargetWorld.x - _tmpHeadWorld.x;
    const hdy = gazeTargetWorld.y - (_tmpHeadWorld.y + 0.075);
    const hdz = gazeTargetWorld.z - _tmpHeadWorld.z;

    const desiredHeadYaw = THREE.MathUtils.clamp(
      Math.atan2(-hdx, -hdz) * 0.5,
      -0.48,
      0.48
    );
    const emotionPitchOffset =
      sadWeight * 0.04 - happyWeight * 0.018 + (behavior?.nodImpulse ?? 0);
    const speechNod =
      speechWeight *
      (Math.sin(elapsed * 4.1) * 0.02 + Math.sin(elapsed * 2.3) * 0.012);

    const desiredHeadPitch = THREE.MathUtils.clamp(
      -Math.atan2(hdy, Math.max(Math.hypot(hdx, hdz), 0.01)) * 0.38 +
        emotionPitchOffset +
        speechNod,
      -0.26,
      0.22
    );

    const targetRoll =
      behavior?.headTiltRoll ??
      curiousWeight * 0.08 -
        sadWeight * 0.06 +
        happyWeight * Math.sin(elapsed * 2.2) * 0.028 +
        Math.sin(elapsed * 0.75) * 0.014;

    currentHeadYaw = THREE.MathUtils.damp(
      currentHeadYaw,
      desiredHeadYaw,
      5.4,
      delta
    );
    currentHeadPitch = THREE.MathUtils.damp(
      currentHeadPitch,
      desiredHeadPitch,
      5.4,
      delta
    );
    currentHeadRoll = THREE.MathUtils.damp(currentHeadRoll, targetRoll, 4.6, delta);

    if (spine1Bone) {
      const sway = Math.sin(elapsed * 0.82) * 0.012;
      _tmpEuler.set(sadWeight * 0.018 + typingBlend * 0.012, sway, 0);
      _tmpQuat.setFromEuler(_tmpEuler);
      spine1Bone.quaternion.copy(baseSpine1Quat).multiply(_tmpQuat);
    }

    if (spine2Bone) {
      const breath =
        Math.sin(elapsed * 1.45) * 0.012 +
        happyWeight * speechWeight * Math.sin(elapsed * 9.5) * 0.007;
      _tmpEuler.set(breath + sadWeight * 0.018, 0, 0);
      _tmpQuat.setFromEuler(_tmpEuler);
      spine2Bone.quaternion.copy(baseSpine2Quat).multiply(_tmpQuat);
    }

    if (neckBone) {
      _tmpEuler.set(
        currentHeadPitch * 0.36,
        currentHeadYaw * 0.36,
        currentHeadRoll * 0.32
      );
      _tmpQuat.setFromEuler(_tmpEuler);
      neckBone.quaternion.copy(baseNeckQuat).multiply(_tmpQuat);
    }

    _tmpEuler.set(
      currentHeadPitch * 0.64,
      currentHeadYaw * 0.64,
      currentHeadRoll * 0.68
    );
    _tmpQuat.setFromEuler(_tmpEuler);
    headBone.quaternion.copy(baseHeadQuat).multiply(_tmpQuat);

    // 3. 10-Finger Independent Typing Scheduler + Mouse Operation Kinematics
    const keyRate = 4.6; // ~4.6 keys/sec realistic bursts
    const strokeFloat = elapsed * keyRate;
    const strokeIdx = Math.floor(strokeFloat);
    const strokePhase = strokeFloat - strokeIdx;
    // Brief natural micro-pauses every 11th stroke for realistic cadence
    const isBurstPause = strokeIdx % 11 === 10;
    const activeSpec = TYPING_PATTERN[strokeIdx % TYPING_PATTERN.length];
    const pressCurve =
      !isBurstPause && typingBlend > 0.35
        ? Math.pow(Math.sin(Math.min(1, strokePhase * 1.35) * Math.PI), 1.3)
        : 0;

    activeKeystroke.keyIndex = activeSpec.keyIndex;
    if (typingBlend > 0.45 && pressCurve > 0.12) {
      activeKeystroke.active = true;
      activeKeystroke.pressDepth = pressCurve * typingBlend;
      activeKeystroke.side = activeSpec.side;
      activeKeystroke.finger = activeSpec.finger;
    } else {
      activeKeystroke.active = false;
      activeKeystroke.pressDepth = 0;
    }

    const tgtLeftShiftX =
      typingBlend > 0.35 && activeSpec.side === 'left'
        ? (behavior?.activeKeyWorldPos && pressCurve > 0.05
            ? THREE.MathUtils.clamp((behavior.activeKeyWorldPos.x - (_kbWristLeft.x + 0.02)) * 0.42, -0.026, 0.026)
            : activeSpec.wristDx) * typingBlend
        : 0;
    const tgtLeftShiftZ =
      typingBlend > 0.35 && activeSpec.side === 'left'
        ? (behavior?.activeKeyWorldPos && pressCurve > 0.05
            ? THREE.MathUtils.clamp((behavior.activeKeyWorldPos.z - 0.43) * 0.52, -0.022, 0.022)
            : activeSpec.wristDz) * typingBlend
        : 0;
    const tgtRightShiftX =
      typingBlend > 0.35 && activeSpec.side === 'right'
        ? (behavior?.activeKeyWorldPos && pressCurve > 0.05
            ? THREE.MathUtils.clamp((behavior.activeKeyWorldPos.x - (_kbWristRight.x - 0.02)) * 0.42, -0.028, 0.032)
            : activeSpec.wristDx) * typingBlend
        : 0;
    const tgtRightShiftZ =
      typingBlend > 0.35 && activeSpec.side === 'right'
        ? (behavior?.activeKeyWorldPos && pressCurve > 0.05
            ? THREE.MathUtils.clamp((behavior.activeKeyWorldPos.z - 0.43) * 0.52, -0.022, 0.022)
            : activeSpec.wristDz) * typingBlend
        : 0;

    leftWristShiftX = THREE.MathUtils.damp(leftWristShiftX, tgtLeftShiftX, 12, delta);
    leftWristShiftZ = THREE.MathUtils.damp(leftWristShiftZ, tgtLeftShiftZ, 12, delta);
    rightWristShiftX = THREE.MathUtils.damp(rightWristShiftX, tgtRightShiftX, 12, delta);
    rightWristShiftZ = THREE.MathUtils.damp(rightWristShiftZ, tgtRightShiftZ, 12, delta);

    currentMouseOffsetX = THREE.MathUtils.damp(
      currentMouseOffsetX,
      behavior?.mouseOffsetX ?? 0,
      14,
      delta
    );
    currentMouseOffsetZ = THREE.MathUtils.damp(
      currentMouseOffsetZ,
      behavior?.mouseOffsetZ ?? 0,
      14,
      delta
    );

    // Compute blended Left & Right IK wrist targets + clavicle protraction coupling
    const breathLift = Math.sin(elapsed * 1.45) * 0.0025;
    _leftWristTarget.set(
      _kbWristLeft.x +
        leftWristShiftX -
        gestureBlend * 0.03 +
        mouseBlend * -0.015,
      _kbWristLeft.y + breathLift + gestureBlend * 0.008,
      _kbWristLeft.z + leftWristShiftZ + gestureBlend * 0.02
    );
    _leftPoleTarget.copy(_kbPoleLeft);
    _leftFingerFwd.copy(_kbFwdLeft);
    _leftPalmNormal.copy(_kbPalmLeft);

    // Right wrist blends smoothly between Keyboard, Sculpted Mouse, and Conversational Gesture
    const kbW = Math.max(0.0001, typingBlend);
    const mW = mouseBlend;
    const gW = gestureBlend;
    const sumW = kbW + mW + gW;

    const gestureWaveY = Math.sin(elapsed * 3.1) * 0.018;
    const gestureWaveX = Math.cos(elapsed * 2.2) * 0.022;

    _rightWristTarget.set(
      (kbW * (_kbWristRight.x + rightWristShiftX) +
        mW * (_mouseWristRight.x + currentMouseOffsetX) +
        gW * (_speakWristRight.x + gestureWaveX)) /
        sumW,
      (kbW * (_kbWristRight.y + breathLift) +
        mW * (_mouseWristRight.y + breathLift * 0.5) +
        gW * (_speakWristRight.y + gestureWaveY)) /
        sumW,
      (kbW * (_kbWristRight.z + rightWristShiftZ) +
        mW * (_mouseWristRight.z + currentMouseOffsetZ) +
        gW * _speakWristRight.z) /
        sumW
    );
    _rightPoleTarget.set(
      (kbW * _kbPoleRight.x + mW * _mousePoleRight.x + gW * 0.34) / sumW,
      _kbPoleRight.y,
      _kbPoleRight.z
    );
    _rightFingerFwd
      .set(
        (kbW * _kbFwdRight.x + mW * _mouseFwdRight.x + gW * _speakFwdRight.x) /
          sumW,
        (kbW * _kbFwdRight.y + mW * _mouseFwdRight.y + gW * _speakFwdRight.y) /
          sumW,
        (kbW * _kbFwdRight.z + mW * _mouseFwdRight.z + gW * _speakFwdRight.z) /
          sumW
      )
      .normalize();
    _rightPalmNormal
      .set(
        (kbW * _kbPalmRight.x +
          mW * _mousePalmRight.x +
          gW * _speakPalmRight.x) /
          sumW,
        (kbW * _kbPalmRight.y +
          mW * _mousePalmRight.y +
          gW * _speakPalmRight.y) /
          sumW,
        (kbW * _kbPalmRight.z +
          mW * _mousePalmRight.z +
          gW * _speakPalmRight.z) /
          sumW
      )
      .normalize();

    // Subtle anatomical clavicle/shoulder coupling with arm reach & speech emphasis
    if (leftShoulderBone) {
      _tmpEuler.set(
        gestureBlend * 0.025 + Math.max(0, -leftWristShiftZ) * 0.55,
        0,
        gestureBlend * 0.035 + leftWristShiftX * 0.35
      );
      _tmpQuat.setFromEuler(_tmpEuler);
      leftShoulderBone.quaternion.copy(baseLeftShoulderQuat).multiply(_tmpQuat);
    }
    if (rightShoulderBone) {
      _tmpEuler.set(
        gestureBlend * 0.045 +
          mouseBlend * 0.025 +
          Math.max(0, -rightWristShiftZ) * 0.55,
        -mouseBlend * 0.045,
        -gestureBlend * 0.04 + rightWristShiftX * 0.35
      );
      _tmpQuat.setFromEuler(_tmpEuler);
      rightShoulderBone.quaternion.copy(baseRightShoulderQuat).multiply(_tmpQuat);
    }

    solveTwoBoneArmIK(
      leftArmBone,
      leftForeArmBone,
      leftHandBone,
      _leftWristTarget,
      _leftPoleTarget,
      _leftPalmNormal,
      _leftFingerFwd
    );
    solveTwoBoneArmIK(
      rightArmBone,
      rightForeArmBone,
      rightHandBone,
      _rightWristTarget,
      _rightPoleTarget,
      _rightPalmNormal,
      _rightFingerFwd
    );

    // 4. Independent 10-Finger Articulation (Typing, Mouse Click/Scroll, Conversational Open)
    const isClicking = Boolean(behavior?.mouseClicking);
    const isScrolling = Boolean(behavior?.mouseScrolling);

    for (let fi = 0; fi < FINGERS.length; fi++) {
      const fName = FINGERS[fi];

      // --- Left Hand Finger ---
      let lCurl = 0.08 + Math.sin(elapsed * 1.45 + fi * 0.4) * 0.012;
      let lYaw = 0;
      if (typingBlend > 0.1) {
        const isStruck =
          activeSpec.side === 'left' && activeSpec.finger === fName;
        const baseRest = fName === 'Thumb' ? -0.06 : 0.085;
        const strike = isStruck
          ? pressCurve * (fName === 'Thumb' ? 0.14 : 0.095)
          : -0.018 * Math.sin(elapsed * 8 + fi);
        const typePose = baseRest + strike;
        lCurl = THREE.MathUtils.lerp(lCurl, typePose, typingBlend);
        lYaw = isStruck ? activeSpec.fingerYaw * pressCurve * typingBlend : 0;
      }
      if (mouseBlend > 0.1) {
        // Resting softly on WASD/Shift + occasional Ctrl/Tab tap
        const shortcutTap =
          fName === 'Pinky' && Math.sin(elapsed * 1.7) > 0.88 ? 0.08 : 0;
        const wasdHover = fName === 'Thumb' ? -0.05 : 0.08 + shortcutTap;
        lCurl = THREE.MathUtils.lerp(lCurl, wasdHover, mouseBlend);
      }
      applyFingerPose(leftFingers[fName], lCurl, lYaw, delta, 26);

      // --- Right Hand Finger ---
      let rCurl = 0.08 + Math.sin(elapsed * 1.45 + fi * 0.4 + 1.0) * 0.012;
      let rYaw = 0;
      if (typingBlend > 0.1) {
        const isStruck =
          activeSpec.side === 'right' && activeSpec.finger === fName;
        const baseRest = fName === 'Thumb' ? -0.06 : 0.085;
        const strike = isStruck
          ? pressCurve * (fName === 'Thumb' ? 0.14 : 0.095)
          : -0.018 * Math.cos(elapsed * 8 + fi);
        const typePose = baseRest + strike;
        rCurl = THREE.MathUtils.lerp(rCurl, typePose, typingBlend);
        rYaw = isStruck ? activeSpec.fingerYaw * pressCurve * typingBlend : 0;
      }
      if (mouseBlend > 0.1) {
        let mousePose = 0.06;
        let mouseYaw = 0;
        if (fName === 'Thumb') {
          mousePose = -0.02; // hugs left thumb grip
          mouseYaw = -0.08;
        } else if (fName === 'Index') {
          mousePose = isClicking ? 0.12 : 0.02; // rests flush on LMB & clicks crisply
        } else if (fName === 'Middle') {
          mousePose = isScrolling
            ? 0.04 + Math.sin(elapsed * 14) * 0.06
            : 0.01; // rests flush over scroll wheel & rolls
        } else if (fName === 'Ring') {
          mousePose = 0.12; // drapes smoothly down right mouse contour
        } else {
          mousePose = 0.16; // pinky hugs outer right flank without clipping desk
        }
        rCurl = THREE.MathUtils.lerp(rCurl, mousePose, mouseBlend);
        rYaw = THREE.MathUtils.lerp(rYaw, mouseYaw, mouseBlend);
      }
      if (gestureBlend > 0.1) {
        const openGesture =
          -0.06 + Math.sin(elapsed * 3.4 + fi * 0.35) * 0.05;
        rCurl = THREE.MathUtils.lerp(rCurl, openGesture, gestureBlend);
      }
      applyFingerPose(rightFingers[fName], rCurl, rYaw, delta, 26);
    }

    // 5. Update Eyes onto Gaze Target (with anatomical orbital clamping ±32° yaw / ±24° pitch)
    headBone.updateWorldMatrix(true, false);
    headBone.getWorldQuaternion(_headWorldQ);
    _headInvQ.copy(_headWorldQ).invert();
    const clampEyeToHead = (eye: THREE.Object3D | undefined) => {
      if (!eye) return;
      eye.lookAt(gazeTargetWorld);
      eye.getWorldQuaternion(_eyeLocalQ);
      _eyeLocalQ.premultiply(_headInvQ);
      _eyeLocalEuler.setFromQuaternion(_eyeLocalQ, 'YXZ');
      _eyeLocalEuler.y = THREE.MathUtils.clamp(_eyeLocalEuler.y, -0.56, 0.56);
      _eyeLocalEuler.x = THREE.MathUtils.clamp(_eyeLocalEuler.x, -0.42, 0.42);
      _eyeLocalEuler.z = 0;
      eye.quaternion.setFromEuler(_eyeLocalEuler);
    };
    clampEyeToHead(leftEyeBone);
    if (leftEyeBone) leftPupilAnchor.updateWorldMatrix(true, false);
    clampEyeToHead(rightEyeBone);
    if (rightEyeBone) rightPupilAnchor.updateWorldMatrix(true, false);

    // 6. Physiological Blinking + Word-Level Phoneme/Viseme Lip-Sync + Calibrated Smile
    if (morphMeshes.length > 0) {
      const cycle = elapsed % 4.3;
      let blinkAmount = 0;
      if (cycle > 3.92 && cycle < 4.09) {
        blinkAmount = Math.sin(((cycle - 3.92) / 0.17) * Math.PI);
      } else if (
        cycle > 4.14 &&
        cycle < 4.28 &&
        Math.sin(elapsed * 0.5) > 0.35
      ) {
        blinkAmount = Math.sin(((cycle - 4.14) / 0.14) * Math.PI) * 0.85;
      }
      applyMorphWeight('eyeBlinkLeft', blinkAmount);
      applyMorphWeight('eyeBlinkRight', blinkAmount);

      // Word-level phoneme/viseme evaluation (consumes shared unified clock frame when present)
      const spokenText = behavior?.spokenText ?? '';
      const speechTimeSec = behavior?.speechTimeSec ?? elapsed;
      const visemeFrame =
        behavior?.speechFrame ??
        evaluateSpeechVisemes(
          spokenText,
          speechTimeSec,
          isSpeaking && speechWeight > 0.05
        );
      activeWordIdx = visemeFrame.activeWordIndex;

      const activeSpeakAlpha = isSpeaking ? speechWeight : 0;

      for (let i = 0; i < OCULUS_VISEMES.length; i++) {
        const vName = OCULUS_VISEMES[i];
        const targetV =
          vName === 'viseme_sil'
            ? THREE.MathUtils.lerp(1, visemeFrame.visemes.viseme_sil, activeSpeakAlpha)
            : visemeFrame.visemes[vName] * activeSpeakAlpha;
        const rate = targetV > smoothedVisemes[vName] ? 24 : 16;
        smoothedVisemes[vName] = THREE.MathUtils.damp(
          smoothedVisemes[vName],
          targetV,
          rate,
          delta
        );
        applyMorphWeight(vName, smoothedVisemes[vName]);
      }

      const targetJaw = visemeFrame.jawOpen * activeSpeakAlpha;
      smoothedJawOpen = THREE.MathUtils.damp(
        smoothedJawOpen,
        targetJaw,
        targetJaw > smoothedJawOpen ? 24 : 16,
        delta
      );
      smoothedMouthFunnel = THREE.MathUtils.damp(
        smoothedMouthFunnel,
        visemeFrame.mouthFunnel * activeSpeakAlpha,
        19,
        delta
      );
      smoothedMouthPucker = THREE.MathUtils.damp(
        smoothedMouthPucker,
        visemeFrame.mouthPucker * activeSpeakAlpha,
        19,
        delta
      );
      smoothedMouthClose = THREE.MathUtils.damp(
        smoothedMouthClose,
        visemeFrame.mouthClose * activeSpeakAlpha,
        22,
        delta
      );
      smoothedMouthStretch = THREE.MathUtils.damp(
        smoothedMouthStretch,
        visemeFrame.mouthStretch * activeSpeakAlpha,
        18,
        delta
      );
      smoothedMouthUpperUp = THREE.MathUtils.damp(
        smoothedMouthUpperUp,
        visemeFrame.mouthUpperUp * activeSpeakAlpha,
        20,
        delta
      );
      smoothedMouthLowerDown = THREE.MathUtils.damp(
        smoothedMouthLowerDown,
        visemeFrame.mouthLowerDown * activeSpeakAlpha,
        20,
        delta
      );
      smoothedMouthPress = THREE.MathUtils.damp(
        smoothedMouthPress,
        visemeFrame.mouthPress * activeSpeakAlpha,
        22,
        delta
      );

      applyMorphWeight('jawOpen', smoothedJawOpen);
      applyMorphWeight('mouthOpen', smoothedJawOpen * 0.22);
      applyMorphWeight('mouthFunnel', smoothedMouthFunnel);
      applyMorphWeight('mouthPucker', smoothedMouthPucker);
      applyMorphWeight('mouthClose', smoothedMouthClose);
      applyMorphWeight('mouthStretchLeft', smoothedMouthStretch);
      applyMorphWeight('mouthStretchRight', smoothedMouthStretch);
      applyMorphWeight('mouthUpperUpLeft', smoothedMouthUpperUp);
      applyMorphWeight('mouthUpperUpRight', smoothedMouthUpperUp);
      applyMorphWeight('mouthLowerDownLeft', smoothedMouthLowerDown);
      applyMorphWeight('mouthLowerDownRight', smoothedMouthLowerDown);

      // Smile correction: Use calibrated mouthSmileLeft/Right ONLY (avoid double-stacking mouthSmile!)
      // Attenuate smile gently as jaw opens so speaking while smiling looks warm and natural
      const jawAttenuation = 1 - Math.min(0.55, smoothedJawOpen * 1.4);
      const baseCalmSmile = 0.12 * (1 - sadWeight) + curiousWeight * 0.05;
      const happySmile =
        happyWeight * (0.38 + Math.sin(elapsed * 2.1) * 0.03);
      const smileVal = (baseCalmSmile + happySmile) * jawAttenuation;

      applyMorphWeight('mouthSmileLeft', smileVal);
      applyMorphWeight('mouthSmileRight', smileVal);
      applyMorphWeight('mouthSmile', 0); // Explicitly zero to prevent double-smile lip distortion
      applyMorphWeight(
        'mouthDimpleLeft',
        (happyWeight * 0.14 + 0.04 * (1 - sadWeight)) * jawAttenuation
      );
      applyMorphWeight(
        'mouthDimpleRight',
        (happyWeight * 0.14 + 0.04 * (1 - sadWeight)) * jawAttenuation
      );
      applyMorphWeight(
        'cheekSquintLeft',
        happyWeight * 0.34 + 0.06 * (1 - sadWeight)
      );
      applyMorphWeight(
        'cheekSquintRight',
        happyWeight * 0.34 + 0.06 * (1 - sadWeight)
      );

      // Sad / concerned expression + bilabial lip press blending
      applyMorphWeight('mouthFrownLeft', sadWeight * 0.38 * jawAttenuation);
      applyMorphWeight('mouthFrownRight', sadWeight * 0.38 * jawAttenuation);
      applyMorphWeight('mouthShrugLower', sadWeight * 0.14);
      const sadPress = sadWeight * 0.16 * (1 - activeSpeakAlpha * 0.7);
      const combinedPress = Math.max(sadPress, smoothedMouthPress);
      applyMorphWeight('mouthPressLeft', combinedPress);
      applyMorphWeight('mouthPressRight', combinedPress);

      // Brows & eyelids (Duchenne eye squint on genuine smile + curious brow raise)
      applyMorphWeight(
        'browInnerUp',
        sadWeight * 0.46 + curiousWeight * 0.28
      );
      applyMorphWeight('browDownLeft', sadWeight * 0.12);
      applyMorphWeight('browDownRight', sadWeight * 0.12);
      applyMorphWeight(
        'browOuterUpLeft',
        happyWeight * 0.14 + curiousWeight * 0.14
      );
      applyMorphWeight(
        'browOuterUpRight',
        happyWeight * 0.14 + curiousWeight * 0.36
      );
      applyMorphWeight(
        'eyeSquintLeft',
        happyWeight * 0.28 + sadWeight * 0.14 + 0.05 * (1 - sadWeight)
      );
      applyMorphWeight(
        'eyeSquintRight',
        happyWeight * 0.28 + sadWeight * 0.14 + 0.05 * (1 - sadWeight)
      );
      applyMorphWeight('eyeWideLeft', curiousWeight * 0.16);
      applyMorphWeight('eyeWideRight', curiousWeight * 0.16);
    }
  };

  const getEyeWorldPositions = (
    outLeft: THREE.Vector3,
    outRight: THREE.Vector3,
    outCenter: THREE.Vector3
  ) => {
    if (loadedModelRoot && leftEyeBone && rightEyeBone) {
      leftPupilAnchor.getWorldPosition(outLeft);
      rightPupilAnchor.getWorldPosition(outRight);
    } else {
      outLeft.copy(fallbackLeftEye);
      outRight.copy(fallbackRightEye);
    }
    outCenter.addVectors(outLeft, outRight).multiplyScalar(0.5);
  };

  const dispose = () => {
    disposed = true;
    if (loadedModelRoot) {
      disposeObjectTree(loadedModelRoot);
      loadedModelRoot = null;
    }
    chairDisposables.forEach((d) => d.dispose());
  };

  return {
    root,
    updateGazeAndBlink,
    getEyeWorldPositions,
    getActiveKeystroke: () => activeKeystroke,
    getActiveWordIndex: () => activeWordIdx,
    isLoaded: () => loadedModelRoot !== null,
    dispose,
  };
}
