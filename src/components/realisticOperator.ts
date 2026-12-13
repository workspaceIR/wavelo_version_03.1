import * as THREE from 'three';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';

export type OperatorMood = 'neutral' | 'happy' | 'sad' | 'curious';

export interface OperatorBehaviorInput {
  mood: OperatorMood;
  isSpeaking: boolean;
  speechIntensity?: number;
  headTiltRoll?: number;
  nodImpulse?: number;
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
  isLoaded: () => boolean;
  dispose: () => void;
}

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

/**
 * Loads the realistic full-body 3D operator (`/models/operator.glb`), poses her
 * stationary in the ergonomic chair at the desk, and animates only neck/head,
 * realistic eyes (`LeftEye`/`RightEye`), subtle breathing, and natural blinks.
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
  // 1. ERGONOMIC STUDIO CHAIR (Grounded at y = -0.74, pulled back at z = 0.84)
  // =========================================================================
  const chairGroup = new THREE.Group();
  chairGroup.position.set(0, 0, 0.84);
  root.add(chairGroup);

  const seatGeo = new THREE.BoxGeometry(0.46, 0.065, 0.44);
  const seatCushion = new THREE.Mesh(seatGeo, chairFabricMat);
  seatCushion.position.set(0, -0.195, 0.0);
  seatCushion.castShadow = !isSoftwareGl;
  seatCushion.receiveShadow = !isSoftwareGl;
  chairGroup.add(seatCushion);
  chairDisposables.push(seatGeo);

  const cylGeo = new THREE.CylinderGeometry(0.026, 0.03, 0.51, 20);
  const gasCylinder = new THREE.Mesh(cylGeo, chairMetalMat);
  gasCylinder.position.set(0, -0.475, 0.02);
  chairGroup.add(gasCylinder);
  chairDisposables.push(cylGeo);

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

  const spineBarGeo = new THREE.BoxGeometry(0.06, 0.48, 0.035);
  const spineBar = new THREE.Mesh(spineBarGeo, chairMetalMat);
  spineBar.position.set(0, 0.04, 0.23);
  spineBar.rotation.x = 0.08;
  chairGroup.add(spineBar);
  chairDisposables.push(spineBarGeo);

  const backrestGeo = new THREE.BoxGeometry(0.42, 0.48, 0.045);
  const backrest = new THREE.Mesh(backrestGeo, chairFabricMat);
  backrest.position.set(0, 0.17, 0.22);
  backrest.rotation.x = 0.08;
  backrest.castShadow = !isSoftwareGl;
  chairGroup.add(backrest);
  chairDisposables.push(backrestGeo);

  // =========================================================================
  // 2. LOADED GLB CHARACTER STATE & ANCHORS
  // =========================================================================
  const modelWrapper = new THREE.Group();
  // Positioned behind desk front edge (desk edge z = +0.65):
  // Hips sit at (0, -0.123, 0.80), chest/belly clear desk edge,
  // eyes sit at (y ≈ 0.468, z ≈ 0.80), wrists/hands rest ON TOP of desk (y ≈ 0.032, z ≈ 0.40..0.52)
  modelWrapper.position.set(0, -1.16, 0.84);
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
  let leftForeArmBone: THREE.Object3D | undefined;
  let rightForeArmBone: THREE.Object3D | undefined;

  const baseSpine1Quat = new THREE.Quaternion();
  const baseSpine2Quat = new THREE.Quaternion();
  const baseNeckQuat = new THREE.Quaternion();
  const baseHeadQuat = new THREE.Quaternion();
  const baseLeftForeArmQuat = new THREE.Quaternion();
  const baseRightForeArmQuat = new THREE.Quaternion();

  const leftPupilAnchor = new THREE.Object3D();
  const rightPupilAnchor = new THREE.Object3D();
  // Fallback positions until GLB completes initial local parse (~30ms)
  const fallbackLeftEye = new THREE.Vector3(-0.034, 0.468, 0.8);
  const fallbackRightEye = new THREE.Vector3(0.034, 0.468, 0.8);

  const morphMeshes: Array<{
    mesh: THREE.Mesh;
    dict: Record<string, number>;
  }> = [];

  let currentHeadYaw = 0;
  let currentHeadPitch = 0;
  let currentHeadRoll = 0;
  let happyWeight = 0;
  let sadWeight = 0;
  let curiousWeight = 0;
  let speechWeight = 0;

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
          // Prevent posed limbs from getting culled against standing bind bounds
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

      // Apply balanced, natural seated ergonomic posture (relaxed shoulders, upright spine, hands over desk)
      const spine = boneMap.get('Spine');
      spine1Bone = boneMap.get('Spine1');
      spine2Bone = boneMap.get('Spine2');
      neckBone = boneMap.get('Neck');
      headBone = boneMap.get('Head');
      leftEyeBone = boneMap.get('LeftEye');
      rightEyeBone = boneMap.get('RightEye');
      leftForeArmBone = boneMap.get('LeftForeArm');
      rightForeArmBone = boneMap.get('RightForeArm');

      rotateBoneAroundWorldAxis(spine, _worldX, 0.065);
      rotateBoneAroundWorldAxis(spine1Bone, _worldX, 0.04);
      rotateBoneAroundWorldAxis(spine2Bone, _worldX, 0.035);
      rotateBoneAroundWorldAxis(neckBone, _worldX, -0.09);

      // Relax shoulders slightly downward so upper body looks soft and natural
      rotateBoneAroundWorldAxis(boneMap.get('LeftShoulder'), _worldZ, -0.04);
      rotateBoneAroundWorldAxis(boneMap.get('RightShoulder'), _worldZ, 0.04);

      // Thighs forward under desk, shins vertical so feet rest cleanly at floor y=-0.71
      rotateBoneAroundWorldAxis(
        boneMap.get('LeftUpLeg'),
        _worldX,
        Math.PI * 0.43
      );
      rotateBoneAroundWorldAxis(
        boneMap.get('RightUpLeg'),
        _worldX,
        Math.PI * 0.43
      );
      rotateBoneAroundWorldAxis(boneMap.get('LeftUpLeg'), _worldY, 0.045);
      rotateBoneAroundWorldAxis(boneMap.get('RightUpLeg'), _worldY, -0.045);

      rotateBoneAroundWorldAxis(
        boneMap.get('LeftLeg'),
        _worldX,
        -Math.PI * 0.43
      );
      rotateBoneAroundWorldAxis(
        boneMap.get('RightLeg'),
        _worldX,
        -Math.PI * 0.43
      );
      rotateBoneAroundWorldAxis(boneMap.get('LeftFoot'), _worldX, 0.08);
      rotateBoneAroundWorldAxis(boneMap.get('RightFoot'), _worldX, 0.08);

      // Upper arms relaxed naturally close to torso, elbows comfortably above desk
      rotateBoneAroundWorldAxis(boneMap.get('LeftArm'), _worldZ, 0.21);
      rotateBoneAroundWorldAxis(boneMap.get('LeftArm'), _worldX, 0.32);
      rotateBoneAroundWorldAxis(boneMap.get('RightArm'), _worldZ, -0.21);
      rotateBoneAroundWorldAxis(boneMap.get('RightArm'), _worldX, 0.32);

      // Forearms angled naturally inward onto keyboard & sculpted mouse
      rotateBoneAroundWorldAxis(leftForeArmBone, _worldX, 0.58);
      rotateBoneAroundWorldAxis(leftForeArmBone, _worldY, -0.22);
      rotateBoneAroundWorldAxis(rightForeArmBone, _worldX, 0.58);
      rotateBoneAroundWorldAxis(rightForeArmBone, _worldY, 0.16);

      // Pronate hands gently over keycaps and mouse crown
      rotateBoneAroundWorldAxis(boneMap.get('LeftHand'), _worldZ, -0.48);
      rotateBoneAroundWorldAxis(boneMap.get('LeftHand'), _worldX, 0.05);
      rotateBoneAroundWorldAxis(boneMap.get('RightHand'), _worldZ, 0.48);
      rotateBoneAroundWorldAxis(boneMap.get('RightHand'), _worldX, 0.04);

      // Soft natural finger curl resting lightly on keycaps & mouse buttons
      const fingerNames = ['Index', 'Middle', 'Ring', 'Pinky'];
      for (const side of ['Left', 'Right']) {
        for (const f of fingerNames) {
          rotateBoneAroundWorldAxis(
            boneMap.get(`${side}Hand${f}1`),
            _worldX,
            -0.14
          );
          rotateBoneAroundWorldAxis(
            boneMap.get(`${side}Hand${f}2`),
            _worldX,
            -0.2
          );
        }
      }

      // Snapshot base neutral rotations before live gaze & conversational offsets
      if (spine1Bone) baseSpine1Quat.copy(spine1Bone.quaternion);
      if (spine2Bone) baseSpine2Quat.copy(spine2Bone.quaternion);
      if (neckBone) baseNeckQuat.copy(neckBone.quaternion);
      if (headBone) baseHeadQuat.copy(headBone.quaternion);
      if (leftForeArmBone)
        baseLeftForeArmQuat.copy(leftForeArmBone.quaternion);
      if (rightForeArmBone)
        baseRightForeArmQuat.copy(rightForeArmBone.quaternion);

      // Attach exact corneal pupil anchors to the GLB eye bones (front pole = +0.014 Z)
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
      9.0,
      delta
    );

    // 1. Rotate Neck + Head naturally toward gaze target + expressive conversational tilts & nods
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
      sadWeight * 0.045 - happyWeight * 0.02 + (behavior?.nodImpulse ?? 0);
    const speechNod =
      speechWeight *
      (Math.sin(elapsed * 4.1) * 0.022 + Math.sin(elapsed * 2.3) * 0.014);

    const desiredHeadPitch = THREE.MathUtils.clamp(
      -Math.atan2(hdy, Math.max(Math.hypot(hdx, hdz), 0.01)) * 0.38 +
        emotionPitchOffset +
        speechNod,
      -0.26,
      0.22
    );

    const targetRoll =
      behavior?.headTiltRoll ??
      curiousWeight * 0.085 -
        sadWeight * 0.065 +
        happyWeight * Math.sin(elapsed * 2.2) * 0.032 +
        Math.sin(elapsed * 0.75) * 0.015;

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
      _tmpEuler.set(sadWeight * 0.018, sway, 0);
      _tmpQuat.setFromEuler(_tmpEuler);
      spine1Bone.quaternion.copy(baseSpine1Quat).multiply(_tmpQuat);
    }

    if (spine2Bone) {
      const breath =
        Math.sin(elapsed * 1.45) * 0.012 +
        happyWeight * speechWeight * Math.sin(elapsed * 9.5) * 0.008;
      _tmpEuler.set(breath + sadWeight * 0.02, 0, 0);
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

    // Subtle natural conversational hand/forearm micro-motion while talking
    if (leftForeArmBone) {
      const gestureL =
        speechWeight * Math.sin(elapsed * 3.1) * 0.028 +
        Math.sin(elapsed * 1.45) * 0.006;
      _tmpEuler.set(-gestureL, 0, gestureL * 0.4);
      _tmpQuat.setFromEuler(_tmpEuler);
      leftForeArmBone.quaternion.copy(baseLeftForeArmQuat).multiply(_tmpQuat);
    }
    if (rightForeArmBone) {
      const gestureR =
        speechWeight * Math.cos(elapsed * 2.7 + 0.6) * 0.024 +
        Math.sin(elapsed * 1.45) * 0.006;
      _tmpEuler.set(-gestureR, 0, -gestureR * 0.4);
      _tmpQuat.setFromEuler(_tmpEuler);
      rightForeArmBone.quaternion.copy(baseRightForeArmQuat).multiply(_tmpQuat);
    }

    // 2. Update head/eye chain & rotate real LeftEye & RightEye bones onto gaze target
    headBone.updateWorldMatrix(true, false);
    if (leftEyeBone) {
      leftEyeBone.lookAt(gazeTargetWorld);
      leftPupilAnchor.updateWorldMatrix(true, false);
    }
    if (rightEyeBone) {
      rightEyeBone.lookAt(gazeTargetWorld);
      rightPupilAnchor.updateWorldMatrix(true, false);
    }

    // 3. Natural physiological blinking + gentle ARKit emotional expressions & subtle lip-sync
    if (morphMeshes.length > 0) {
      const cycle = elapsed % 4.3;
      let blinkAmount = 0;
      if (cycle > 3.92 && cycle < 4.09) {
        blinkAmount = Math.sin(((cycle - 3.92) / 0.17) * Math.PI);
      } else if (cycle > 4.14 && cycle < 4.28 && Math.sin(elapsed * 0.5) > 0.35) {
        // Occasional natural double-blink
        blinkAmount = Math.sin(((cycle - 4.14) / 0.14) * Math.PI) * 0.85;
      }
      applyMorphWeight('eyeBlinkLeft', blinkAmount);
      applyMorphWeight('eyeBlinkRight', blinkAmount);

      // Organic multi-frequency conversational syllable envelope (subtle, never wide-open)
      const phraseGate =
        0.65 + 0.35 * Math.sin(elapsed * 2.4 + 0.4);
      const rawSyllable =
        Math.sin(elapsed * 10.2) * 0.5 +
        Math.sin(elapsed * 16.1 + 0.9) * 0.32 +
        Math.sin(elapsed * 5.4) * 0.18;
      const syllable = Math.max(0, rawSyllable) * phraseGate;
      const talk = speechWeight * syllable;
      const softLaughPulse =
        happyWeight *
        speechWeight *
        Math.max(0, Math.sin(elapsed * 10.5)) *
        0.07;

      const jawOpenAmt = THREE.MathUtils.clamp(
        talk * 0.22 + softLaughPulse,
        0,
        0.26
      );
      const visemeAa = talk * (0.2 + 0.14 * Math.sin(elapsed * 4.4));
      const visemeE = talk * Math.max(0, Math.cos(elapsed * 5.2)) * 0.24;
      const visemeO = talk * Math.max(0, Math.sin(elapsed * 3.7 + 1.4)) * 0.18;
      const visemePP =
        speechWeight * Math.max(0, -rawSyllable) * 0.16;

      applyMorphWeight('jawOpen', jawOpenAmt);
      applyMorphWeight('mouthOpen', jawOpenAmt * 0.25);
      applyMorphWeight('viseme_aa', visemeAa);
      applyMorphWeight('viseme_E', visemeE);
      applyMorphWeight('viseme_O', visemeO);
      applyMorphWeight('viseme_PP', visemePP);
      applyMorphWeight('mouthFunnel', visemeO * 0.3);

      // Gentle, warm smiling & soft laugh expression (pleasant even when idle/curious)
      const baseCalmSmile = 0.18 * (1 - sadWeight) + curiousWeight * 0.08;
      const smileVal =
        baseCalmSmile + happyWeight * (0.42 + softLaughPulse * 1.4);
      applyMorphWeight('mouthSmileLeft', smileVal);
      applyMorphWeight('mouthSmileRight', smileVal);
      applyMorphWeight('mouthSmile', happyWeight * 0.22 + 0.06 * (1 - sadWeight));
      applyMorphWeight('cheekSquintLeft', happyWeight * 0.38 + 0.08 * (1 - sadWeight));
      applyMorphWeight('cheekSquintRight', happyWeight * 0.38 + 0.08 * (1 - sadWeight));

      // Softened sad / concerned expression
      applyMorphWeight('mouthFrownLeft', sadWeight * 0.44);
      applyMorphWeight('mouthFrownRight', sadWeight * 0.44);
      applyMorphWeight('mouthShrugLower', sadWeight * 0.16);
      applyMorphWeight(
        'mouthPressLeft',
        sadWeight * 0.18 * (1 - speechWeight * 0.6)
      );
      applyMorphWeight(
        'mouthPressRight',
        sadWeight * 0.18 * (1 - speechWeight * 0.6)
      );

      // Brows & eyelids shared gently across happy, sad, and curious moods
      applyMorphWeight(
        'browInnerUp',
        sadWeight * 0.52 + curiousWeight * 0.32
      );
      applyMorphWeight('browDownLeft', sadWeight * 0.14);
      applyMorphWeight('browDownRight', sadWeight * 0.14);
      applyMorphWeight(
        'browOuterUpLeft',
        happyWeight * 0.18 + curiousWeight * 0.16
      );
      applyMorphWeight(
        'browOuterUpRight',
        happyWeight * 0.18 + curiousWeight * 0.4
      );
      applyMorphWeight(
        'eyeSquintLeft',
        happyWeight * 0.28 + sadWeight * 0.16 + 0.06 * (1 - sadWeight)
      );
      applyMorphWeight(
        'eyeSquintRight',
        happyWeight * 0.28 + sadWeight * 0.16 + 0.06 * (1 - sadWeight)
      );
      applyMorphWeight('eyeWideLeft', curiousWeight * 0.18);
      applyMorphWeight('eyeWideRight', curiousWeight * 0.18);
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
    isLoaded: () => loadedModelRoot !== null,
    dispose,
  };
}
