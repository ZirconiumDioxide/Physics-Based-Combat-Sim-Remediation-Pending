// Clean AgentController interface, ScriptedFighterController (HEMA/Boxing), and ManualTestRigController

import { getWeaponSpec, isUnarmedPreset } from './equipment';
import { clamp, distXZ } from './math';
import type {
  Action,
  AgentController,
  GuardPoseId,
  JointName,
  JointTarget,
  ManualManeuverId,
  Observation,
  Vec3,
} from './types';

function makeGuardJoints(
  guard: GuardPoseId,
  unarmed: boolean,
  hasShield: boolean,
  isPolearm = false,
  isTwoHanded = false,
): Partial<Record<
  'shoulderR' | 'elbowR' | 'wristR' | 'shoulderL' | 'elbowL' | 'wristL',
  JointTarget
>> {
  if (unarmed) {
    return {
      shoulderR: { eulerXYZ: { x: -0.95, y: 0.28, z: -0.22 } },
      elbowR: { eulerXYZ: { x: -1.85, y: 0, z: 0 } },
      wristR: { eulerXYZ: { x: 0, y: 0, z: 0 } },
      shoulderL: { eulerXYZ: { x: -1.05, y: -0.25, z: 0.2 } },
      elbowL: { eulerXYZ: { x: -1.75, y: 0, z: 0 } },
      wristL: { eulerXYZ: { x: 0, y: 0, z: 0 } },
    };
  }

  // Dedicated Spear / Polearm two-handed outside-flank guard postures calibrated for 0.65 m grip spacing:
  // Rear right hand held outside right hip/ribs so rear haft sweeps clear while +0.65m grip sits
  // comfortably inside handL's IK reach.
  if (isPolearm) {
    const leftIdle: JointTarget = { eulerXYZ: { x: -1.08, y: -0.34, z: 0.12 } };
    const leftElbow: JointTarget = { eulerXYZ: { x: -0.52, y: 0, z: 0 } };
    const wristLZero: JointTarget = { eulerXYZ: { x: 0, y: 0, z: 0 } };
    switch (guard) {
      case 'vom_tag':
      case 'ochs':
        // High outside-flank spear point aimed at opponent head/upper chest
        return {
          shoulderR: { eulerXYZ: { x: 0.24, y: 0.32, z: -0.18 } },
          elbowR: { eulerXYZ: { x: -1.80, y: 0, z: 0 } },
          wristR: { eulerXYZ: { x: 0.14, y: 0.26, z: 0 } },
          shoulderL: leftIdle,
          elbowL: leftElbow,
          wristL: wristLZero,
        };
      case 'alber':
        // Low outside-flank spear point guarding knee/belly line
        return {
          shoulderR: { eulerXYZ: { x: 0.44, y: 0.32, z: -0.16 } },
          elbowR: { eulerXYZ: { x: -1.72, y: 0, z: 0 } },
          wristR: { eulerXYZ: { x: 0.28, y: 0.26, z: 0 } },
          shoulderL: leftIdle,
          elbowL: leftElbow,
          wristL: wristLZero,
        };
      case 'parry_high':
        // Strong angled shaft deflection held clear outside right chest line
        return {
          shoulderR: { eulerXYZ: { x: 0.22, y: 0.34, z: -0.18 }, stiffness: 220 },
          elbowR: { eulerXYZ: { x: -1.76, y: 0, z: 0 }, stiffness: 170 },
          wristR: { eulerXYZ: { x: 0.18, y: 0.26, z: 0.1 }, stiffness: 135 },
          shoulderL: leftIdle,
          elbowL: leftElbow,
          wristL: wristLZero,
        };
      case 'pflug':
      default:
        // Classic horizontal outside-flank spear guard matching world.ts Frame-0 pose
        return {
          shoulderR: { eulerXYZ: { x: 0.35, y: 0.34, z: -0.18 } },
          elbowR: { eulerXYZ: { x: -1.78, y: 0, z: 0 } },
          wristR: { eulerXYZ: { x: 0.20, y: 0.26, z: 0 } },
          shoulderL: leftIdle,
          elbowL: leftElbow,
          wristL: wristLZero,
        };
    }
  }

  // I.33 Buckler Guard: left arm extended forward at chest/shoulder height, buckler face
  // pointing straight out of the fist toward the opponent to screen torso & sword hand!
  const shieldL: JointTarget = hasShield
    ? { eulerXYZ: { x: -1.32, y: -0.22, z: 0.08 }, stiffness: 190 }
    : { eulerXYZ: { x: -0.55, y: -0.28, z: 0.28 } };
  const shieldElbowL: JointTarget = hasShield
    ? { eulerXYZ: { x: -0.28, y: 0, z: 0 }, stiffness: 150 }
    : { eulerXYZ: { x: -1.35, y: 0, z: 0 } };
  const shieldWristL: JointTarget = hasShield
    ? { eulerXYZ: { x: 0.04, y: 0.16, z: 0 }, stiffness: 95 }
    : { eulerXYZ: { x: 0, y: 0, z: 0 } };

  // Two-handed Longsword centers the hilt cleanly in front of the torso midline (adducted +Z,
  // inward +Y) so handL stays comfortably seated on the pommel (distL ~ 0.47-0.49m) in every guard
  switch (guard) {
    case 'vom_tag':
      // High guard above right shoulder, blade angled up-forward ready to cleave down
      return {
        shoulderR: {
          eulerXYZ: isTwoHanded ? { x: -1.62, y: 0.48, z: 0.36 } : { x: -1.85, y: 0.16, z: -0.22 },
        },
        elbowR: { eulerXYZ: { x: isTwoHanded ? -1.25 : -0.85, y: 0, z: 0 } },
        wristR: { eulerXYZ: { x: isTwoHanded ? 0.25 : 0.15, y: 0, z: 0 } },
        shoulderL: shieldL,
        elbowL: shieldElbowL,
        wristL: shieldWristL,
      };
    case 'pflug':
      // Mid thrusting guard (point directed straight forward toward opponent chest!)
      return {
        shoulderR: {
          eulerXYZ: isTwoHanded ? { x: -0.82, y: 0.56, z: 0.36 } : { x: -0.62, y: 0.2, z: -0.14 },
        },
        elbowR: { eulerXYZ: { x: isTwoHanded ? -1.25 : -0.82, y: 0, z: 0 } },
        wristR: { eulerXYZ: { x: isTwoHanded ? 0.52 : 0.42, y: 0, z: 0 } },
        shoulderL: shieldL,
        elbowL: shieldElbowL,
        wristL: shieldWristL,
      };
    case 'alber':
      // Low guard with point forward and low
      return {
        shoulderR: {
          eulerXYZ: isTwoHanded ? { x: -0.62, y: 0.56, z: 0.38 } : { x: -0.32, y: 0.2, z: -0.1 },
        },
        elbowR: { eulerXYZ: { x: isTwoHanded ? -1.12 : -0.35, y: 0, z: 0 } },
        wristR: { eulerXYZ: { x: 0.52, y: 0, z: 0 } },
        shoulderL: shieldL,
        elbowL: shieldElbowL,
        wristL: shieldWristL,
      };
    case 'ochs':
      // High hanging guard above head with point aimed forward at opponent face
      return {
        shoulderR: {
          eulerXYZ: isTwoHanded ? { x: -1.55, y: 0.54, z: 0.36 } : { x: -1.9, y: 0.32, z: -0.05 },
        },
        elbowR: { eulerXYZ: { x: isTwoHanded ? -1.15 : -0.65, y: 0, z: 0 } },
        wristR: { eulerXYZ: { x: isTwoHanded ? 0.72 : 0.82, y: 0, z: isTwoHanded ? 0.15 : 0.2 } },
        shoulderL: shieldL,
        elbowL: shieldElbowL,
        wristL: shieldWristL,
      };
    case 'parry_high':
      // Cross-body high parry presenting blade & crossguard cleanly in front of chest/head
      return {
        shoulderR: {
          eulerXYZ: isTwoHanded ? { x: -1.12, y: 0.58, z: 0.4 } : { x: -1.25, y: 0.45, z: 0.22 },
          stiffness: 220,
        },
        elbowR: { eulerXYZ: { x: isTwoHanded ? -1.12 : -0.75, y: 0, z: 0 }, stiffness: 165 },
        wristR: {
          eulerXYZ: isTwoHanded ? { x: 0.35, y: 0.1, z: 0.48 } : { x: 0.15, y: 0.1, z: 0.65 },
          stiffness: 130,
        },
        shoulderL: hasShield
          ? { eulerXYZ: { x: -1.38, y: -0.26, z: 0.06 }, stiffness: 205 }
          : { eulerXYZ: { x: -1.35, y: -0.28, z: 0.12 }, stiffness: 175 },
        elbowL: hasShield
          ? { eulerXYZ: { x: -0.24, y: 0, z: 0 }, stiffness: 165 }
          : { eulerXYZ: { x: -0.85, y: 0, z: 0 } },
        wristL: shieldWristL,
      };
    default:
      return makeGuardJoints('pflug', false, hasShield, isPolearm, isTwoHanded);
  }
}

type AttackKind = 'overhead_cut' | 'diagonal_cut' | 'thrust' | 'jab_cross' | 'shove' | 'flat_slap';

/**
 * Computes articulated limb joint targets for windup -> active -> recovery phases of any combat maneuver.
 */
function buildAttackPose(
  kind: AttackKind,
  phase: 'windup' | 'active' | 'recovery',
  hasShield: boolean,
  isPolearm = false,
  isTwoHanded = false,
): {
  joints: Partial<Record<
    'shoulderR' | 'elbowR' | 'wristR' | 'shoulderL' | 'elbowL' | 'wristL',
    JointTarget
  >>;
  torsoLeanPitch: number;
  torsoTwistYaw: number;
  lungeSpeed: number;
  label: string;
} {
  const shieldL: JointTarget = hasShield
    ? { eulerXYZ: { x: -1.32, y: -0.22, z: 0.08 }, stiffness: 190 }
    : { eulerXYZ: { x: -0.45, y: -0.2, z: 0.35 } };
  const shieldElbowL: JointTarget = hasShield
    ? { eulerXYZ: { x: -0.28, y: 0, z: 0 }, stiffness: 150 }
    : { eulerXYZ: { x: -1.1, y: 0, z: 0 } };
  const shieldWristL: JointTarget = hasShield
    ? { eulerXYZ: { x: 0.04, y: 0.16, z: 0 }, stiffness: 95 }
    : { eulerXYZ: { x: 0, y: 0, z: 0 } };

  // Dedicated linear two-handed Spear outside-flank thrust & sweep poses
  if (isPolearm && (kind === 'thrust' || kind === 'diagonal_cut' || kind === 'overhead_cut')) {
    if (phase === 'windup') {
      return {
        joints: {
          // Coil rear right hand back outside right hip while keeping +0.65m grip inside handL reach
          shoulderR: { eulerXYZ: { x: 0.54, y: 0.28, z: -0.24 }, stiffness: 210 },
          elbowR: { eulerXYZ: { x: -1.86, y: 0, z: 0 }, stiffness: 165 },
          wristR: { eulerXYZ: { x: 0.36, y: 0.24, z: 0 }, stiffness: 145 },
          shoulderL: shieldL,
          elbowL: shieldElbowL,
        },
        torsoLeanPitch: 0.04,
        torsoTwistYaw: -0.44,
        lungeSpeed: 0.5,
        label: kind === 'thrust' ? 'Spear Coil' : 'Polearm Windup',
      };
    }
    if (phase === 'active') {
      const isSweep = kind !== 'thrust';
      return {
        joints: {
          // Drive rear hand linearly forward outside the right flank with full body lunge for a crisp spear thrust
          shoulderR: {
            eulerXYZ: isSweep
              ? { x: 0.18, y: 0.32, z: -0.18 }
              : { x: 0.16, y: 0.28, z: -0.20 },
            stiffness: 280,
            damping: 14,
          },
          elbowR: { eulerXYZ: { x: isSweep ? -1.48 : -1.52, y: 0, z: 0 }, stiffness: 215, damping: 11 },
          wristR: { eulerXYZ: { x: isSweep ? 0.46 : 0.48, y: 0.24, z: isSweep ? 0.12 : 0 }, stiffness: 165, damping: 9 },
          shoulderL: shieldL,
          elbowL: shieldElbowL,
        },
        torsoLeanPitch: 0.2,
        torsoTwistYaw: isSweep ? -0.34 : -0.38,
        lungeSpeed: 2.25,
        label: isSweep ? 'Spear Sweep' : 'Spear Thrust',
      };
    }
    return {
      joints: makeGuardJoints('pflug', false, false, true, true),
      torsoLeanPitch: 0.08,
      torsoTwistYaw: -0.36,
      lungeSpeed: -0.45,
      label: 'Spear Recovery',
    };
  }

  if (kind === 'overhead_cut' || kind === 'diagonal_cut') {
    const diagRoll = kind === 'diagonal_cut' ? 0.28 : 0.04;
    if (phase === 'windup') {
      return {
        joints: {
          // Raised high in Vom Tag above right shoulder
          shoulderR: {
            eulerXYZ: isTwoHanded
              ? { x: -1.72, y: 0.46, z: 0.36 }
              : { x: -2.02, y: 0.14, z: -0.22 },
            stiffness: 220,
          },
          elbowR: { eulerXYZ: { x: isTwoHanded ? -1.25 : -0.85, y: 0, z: 0 }, stiffness: 155 },
          wristR: { eulerXYZ: { x: isTwoHanded ? 0.15 : 0.05, y: 0, z: isTwoHanded ? diagRoll * 0.65 : diagRoll }, stiffness: 120 },
          shoulderL: shieldL,
          elbowL: shieldElbowL,
          wristL: shieldWristL,
        },
        torsoLeanPitch: -0.06,
        torsoTwistYaw: -0.24,
        lungeSpeed: 0.6,
        label: kind === 'diagonal_cut' ? 'Zornhau Windup' : 'Oberhau Windup',
      };
    }
    if (phase === 'active') {
      return {
        joints: {
          // Explosive forward-downward arc straight into opponent with true edge (+Z) leading!
          shoulderR: {
            eulerXYZ: isTwoHanded
              ? { x: -0.78, y: 0.58, z: 0.42 }
              : { x: -0.54, y: 0.24, z: diagRoll },
            stiffness: 295,
            damping: 14,
          },
          elbowR: { eulerXYZ: { x: isTwoHanded ? -0.96 : -0.18, y: 0, z: 0 }, stiffness: 210, damping: 10 },
          wristR: { eulerXYZ: { x: 0.42, y: 0, z: diagRoll * 0.4 }, stiffness: 165, damping: 8 },
          shoulderL: shieldL,
          elbowL: shieldElbowL,
          wristL: shieldWristL,
        },
        torsoLeanPitch: 0.22,
        torsoTwistYaw: 0.32,
        lungeSpeed: 1.85,
        label: kind === 'diagonal_cut' ? 'Zornhau Cut' : 'Oberhau Cut',
      };
    }
    return {
      joints: makeGuardJoints('pflug', false, hasShield, isPolearm, isTwoHanded),
      torsoLeanPitch: 0.08,
      torsoTwistYaw: 0.05,
      lungeSpeed: -0.35,
      label: 'Cut Recovery',
    };
  }

  if (kind === 'flat_slap') {
    // Twists wrist around blade length axis (hand local +Z -> wristR.z = PI/2) so flat side strikes!
    if (phase === 'windup') {
      return {
        joints: {
          shoulderR: { eulerXYZ: { x: -2.0, y: 0.12, z: -0.2 }, stiffness: 220 },
          elbowR: { eulerXYZ: { x: -0.82, y: 0, z: 0 }, stiffness: 155 },
          wristR: { eulerXYZ: { x: 0.05, y: 0, z: Math.PI * 0.5 }, stiffness: 145 },
          shoulderL: shieldL,
          elbowL: shieldElbowL,
          wristL: shieldWristL,
        },
        torsoLeanPitch: -0.05,
        torsoTwistYaw: -0.2,
        lungeSpeed: 0.6,
        label: 'Flat Slap Windup',
      };
    }
    if (phase === 'active') {
      return {
        joints: {
          shoulderR: {
            eulerXYZ: isTwoHanded
              ? { x: -0.78, y: 0.56, z: 0.4 }
              : { x: -0.52, y: 0.2, z: 0.04 },
            stiffness: 295,
            damping: 14,
          },
          elbowR: { eulerXYZ: { x: isTwoHanded ? -0.96 : -0.18, y: 0, z: 0 }, stiffness: 210, damping: 10 },
          wristR: { eulerXYZ: { x: 0.4, y: 0, z: Math.PI * 0.5 }, stiffness: 175, damping: 9 },
          shoulderL: shieldL,
          elbowL: shieldElbowL,
          wristL: shieldWristL,
        },
        torsoLeanPitch: 0.2,
        torsoTwistYaw: 0.28,
        lungeSpeed: 1.8,
        label: 'Flat Slap Test',
      };
    }
    return {
      joints: makeGuardJoints('pflug', false, hasShield, isPolearm, isTwoHanded),
      torsoLeanPitch: 0.06,
      torsoTwistYaw: 0,
      lungeSpeed: -0.3,
      label: 'Flat Slap Recovery',
    };
  }

  if (kind === 'thrust') {
    if (phase === 'windup') {
      return {
        joints: {
          shoulderR: {
            eulerXYZ: isTwoHanded
              ? { x: -0.72, y: 0.54, z: 0.36 }
              : { x: -0.55, y: 0.22, z: -0.16 },
            stiffness: 195,
          },
          elbowR: { eulerXYZ: { x: isTwoHanded ? -1.52 : -1.45, y: 0, z: 0 }, stiffness: 155 },
          wristR: { eulerXYZ: { x: isTwoHanded ? 0.78 : 0.85, y: 0, z: 0 }, stiffness: 150 },
          shoulderL: shieldL,
          elbowL: shieldElbowL,
          wristL: shieldWristL,
        },
        torsoLeanPitch: 0.05,
        torsoTwistYaw: -0.26,
        lungeSpeed: 0.4,
        label: 'Stich Windup',
      };
    }
    if (phase === 'active') {
      return {
        joints: {
          // Arm extended straight forward with wrist pitched so blade +Y aims horizontally straight ahead!
          shoulderR: {
            eulerXYZ: isTwoHanded
              ? { x: -1.04, y: 0.62, z: 0.44 }
              : { x: -1.35, y: 0.2, z: 0.02 },
            stiffness: 280,
            damping: 14,
          },
          elbowR: { eulerXYZ: { x: isTwoHanded ? -0.86 : -0.1, y: 0, z: 0 }, stiffness: 220, damping: 11 },
          wristR: { eulerXYZ: { x: isTwoHanded ? 0.8 : 0.84, y: 0, z: 0 }, stiffness: 175, damping: 9 },
          shoulderL: shieldL,
          elbowL: shieldElbowL,
          wristL: shieldWristL,
        },
        torsoLeanPitch: 0.24,
        torsoTwistYaw: 0.34,
        lungeSpeed: 2.35,
        label: 'Axial Thrust',
      };
    }
    return {
      joints: makeGuardJoints('pflug', false, hasShield, isPolearm, isTwoHanded),
      torsoLeanPitch: 0.08,
      torsoTwistYaw: 0,
      lungeSpeed: -0.5,
      label: 'Thrust Recovery',
    };
  }

  if (kind === 'jab_cross') {
    if (phase === 'windup') {
      return {
        joints: {
          shoulderR: { eulerXYZ: { x: -0.95, y: 0.25, z: -0.25 }, stiffness: 185 },
          elbowR: { eulerXYZ: { x: -2.05, y: 0, z: 0 }, stiffness: 145 },
          shoulderL: { eulerXYZ: { x: -1.45, y: -0.1, z: 0.1 }, stiffness: 180 },
          elbowL: { eulerXYZ: { x: -0.35, y: 0, z: 0 }, stiffness: 145 },
        },
        torsoLeanPitch: 0.08,
        torsoTwistYaw: -0.32,
        lungeSpeed: 0.9,
        label: 'Jab Setup',
      };
    }
    if (phase === 'active') {
      return {
        joints: {
          shoulderR: { eulerXYZ: { x: -1.58, y: 0.24, z: 0.06 }, stiffness: 280, damping: 13 },
          elbowR: { eulerXYZ: { x: -0.12, y: 0, z: 0 }, stiffness: 210, damping: 10 },
          shoulderL: { eulerXYZ: { x: -1.0, y: -0.28, z: 0.22 }, stiffness: 160 },
          elbowL: { eulerXYZ: { x: -1.85, y: 0, z: 0 }, stiffness: 140 },
        },
        torsoLeanPitch: 0.18,
        torsoTwistYaw: 0.42,
        lungeSpeed: 1.8,
        label: 'Power Cross',
      };
    }
    return {
      joints: makeGuardJoints('boxing_high', true, false),
      torsoLeanPitch: 0.08,
      torsoTwistYaw: 0,
      lungeSpeed: -0.5,
      label: 'Guard Recovery',
    };
  }

  // High-Force Shove (two-handed body drive for Ring-Out / stagger test)
  if (phase === 'windup') {
    return {
      joints: {
        shoulderR: { eulerXYZ: { x: -0.9, y: 0.15, z: -0.2 }, stiffness: 200 },
        elbowR: { eulerXYZ: { x: -1.9, y: 0, z: 0 }, stiffness: 160 },
        shoulderL: { eulerXYZ: { x: -0.9, y: -0.15, z: 0.2 }, stiffness: 200 },
        elbowL: { eulerXYZ: { x: -1.9, y: 0, z: 0 }, stiffness: 160 },
      },
      torsoLeanPitch: 0.05,
      torsoTwistYaw: 0,
      lungeSpeed: 0.6,
      label: 'Shove Coil',
    };
  }
  if (phase === 'active') {
    return {
      joints: {
        shoulderR: { eulerXYZ: { x: -1.62, y: 0.2, z: 0.08 }, stiffness: 290, damping: 14 },
        elbowR: { eulerXYZ: { x: -0.15, y: 0, z: 0 }, stiffness: 220, damping: 11 },
        shoulderL: { eulerXYZ: { x: -1.62, y: -0.2, z: -0.08 }, stiffness: 290, damping: 14 },
        elbowL: { eulerXYZ: { x: -0.15, y: 0, z: 0 }, stiffness: 220, damping: 11 },
      },
      torsoLeanPitch: 0.3,
      torsoTwistYaw: 0,
      lungeSpeed: 3.1,
      label: 'High-Force Shove',
    };
  }
  return {
    joints: makeGuardJoints('pflug', false, hasShield, isPolearm, isTwoHanded),
    torsoLeanPitch: 0.08,
    torsoTwistYaw: isPolearm ? -0.46 : 0,
    lungeSpeed: -0.35,
    label: 'Shove Recovery',
  };
}

/**
 * ScriptedFighterController:
 * Balanced PD stance/footwork + guard cycling + distance-aware cuts/thrusts/punches + reactive parry/block.
 */
export class ScriptedFighterController implements AgentController {
  public readonly name = 'Scripted HEMA / Brawler AI';
  private seed: number;
  private rngState: number;
  private guardIndex = 0;
  private guardTimer = 0;
  private attackCooldown = 0.6;
  private activeAttack: AttackKind | null = null;
  private attackElapsed = 0;
  private parryTimer = 0;
  private strafeDir = 1;
  private strafeTimer = 1.6;
  private standingOnly: boolean;
  private smoothedJoints: Partial<Record<JointName, { x: number; y: number; z: number }>> = {};

  constructor(seed = 42, standingOnly = false) {
    this.seed = seed;
    this.rngState = seed >>> 0;
    this.standingOnly = standingOnly;
  }

  private rand(): number {
    // Deterministic Mulberry32 PRNG
    this.rngState = (this.rngState + 0x6d2b79f5) >>> 0;
    let t = Math.imul(this.rngState ^ (this.rngState >>> 15), 1 | this.rngState);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }

  private slewLimitJoints(
    targets: Partial<Record<JointName, JointTarget>>,
    dt: number,
    maxRadPerSec: number,
    seedAngles?: Partial<Record<JointName, Vec3>>,
  ): Partial<Record<JointName, JointTarget>> {
    const maxStep = Math.max(0.05, maxRadPerSec * dt);
    const out: Partial<Record<JointName, JointTarget>> = {};
    for (const key of Object.keys(targets) as JointName[]) {
      const target = targets[key];
      if (!target) continue;
      const seed = seedAngles?.[key];
      const prev = this.smoothedJoints[key] ??
        (seed ? { x: seed.x, y: seed.y, z: seed.z } : { x: target.eulerXYZ.x, y: target.eulerXYZ.y, z: target.eulerXYZ.z });
      const nx = prev.x + clamp(target.eulerXYZ.x - prev.x, -maxStep, maxStep);
      const ny = prev.y + clamp(target.eulerXYZ.y - prev.y, -maxStep, maxStep);
      const nz = prev.z + clamp(target.eulerXYZ.z - prev.z, -maxStep, maxStep);
      this.smoothedJoints[key] = { x: nx, y: ny, z: nz };
      out[key] = { ...target, eulerXYZ: { x: nx, y: ny, z: nz } };
    }
    return out;
  }

  public reset(): void {
    this.rngState = this.seed >>> 0;
    this.guardIndex = Math.abs(this.seed) % 4;
    this.guardTimer = 0.8 + this.rand() * 0.8;
    this.attackCooldown = 0.45 + this.rand() * 0.5;
    this.activeAttack = null;
    this.attackElapsed = 0;
    this.parryTimer = 0;
    this.strafeDir = this.seed % 2 === 0 ? 1 : -1;
    this.strafeTimer = 1.4 + this.rand() * 1.2;
    this.smoothedJoints = {};
  }

  public decide(obs: Observation, dt: number): Action {
    const selfPos = obs.proprio.pelvisPos;
    const oppPos = obs.entities.opponentPelvisPos;
    const dx = oppPos.x - selfPos.x;
    const dz = oppPos.z - selfPos.z;
    const dist = Math.max(0.01, Math.hypot(dx, dz));
    const facingYaw = Math.atan2(dx, dz);

    const spec = getWeaponSpec(obs.weaponPreset);
    const unarmed = isUnarmedPreset(obs.weaponPreset) || !obs.proprio.weaponHeld;
    const guards: GuardPoseId[] = unarmed
      ? ['boxing_high']
      : ['vom_tag', 'pflug', 'ochs', 'alber'];

    if (obs.selfYielded) {
      const sinY = Math.sin(facingYaw);
      const cosY = Math.cos(facingYaw);
      const backSpeed = dist < 3.6 ? -0.45 : -0.15;
      return {
        moveVelocityXZ: {
          x: sinY * backSpeed,
          y: 0,
          z: cosY * backSpeed,
        },
        facingYaw,
        pelvisHeightOffset: -0.05,
        torsoLeanPitch: 0.14,
        torsoTwistYaw: 0,
        torsoLateralBend: 0,
        jointTargets: this.slewLimitJoints(
          {
            shoulderR: { eulerXYZ: { x: -1.42, y: 0.48, z: -0.22 }, stiffness: 165, damping: 12 },
            elbowR: { eulerXYZ: { x: -1.82, y: 0, z: 0 }, stiffness: 135, damping: 10 },
            wristR: { eulerXYZ: { x: 0.05, y: 0, z: 0 }, stiffness: 90, damping: 8 },
            shoulderL: { eulerXYZ: { x: -1.42, y: -0.48, z: 0.22 }, stiffness: 165, damping: 12 },
            elbowL: { eulerXYZ: { x: -1.82, y: 0, z: 0 }, stiffness: 135, damping: 10 },
            wristL: { eulerXYZ: { x: 0.05, y: 0, z: 0 }, stiffness: 90, damping: 8 },
          },
          dt,
          6.5,
          obs.proprio.jointAngles,
        ),
        wristPitch: 0.05,
        wristRoll: 0,
        yieldIntent: 0.95,
        intentLabel: 'Yielded (Cover)',
        isAttacking: false,
        attackPhase: 'idle',
        guardPose: 'boxing_high',
      };
    }

    if (
      !this.standingOnly &&
      obs.entities.opponentAlive &&
      obs.ownConflictWeights &&
      obs.ownConflictWeights[4] >= 2.4
    ) {
      const sinY = Math.sin(facingYaw);
      const cosY = Math.cos(facingYaw);
      const backSpeed = dist < 3.4 ? -0.35 : 0;
      return {
        moveVelocityXZ: {
          x: sinY * backSpeed,
          y: 0,
          z: cosY * backSpeed,
        },
        facingYaw,
        pelvisHeightOffset: -0.04,
        torsoLeanPitch: 0.12,
        torsoTwistYaw: 0,
        torsoLateralBend: 0,
        jointTargets: this.slewLimitJoints(
          {
            shoulderR: { eulerXYZ: { x: -1.42, y: 0.48, z: -0.22 }, stiffness: 165, damping: 12 },
            elbowR: { eulerXYZ: { x: -1.82, y: 0, z: 0 }, stiffness: 135, damping: 10 },
            wristR: { eulerXYZ: { x: 0.05, y: 0, z: 0 }, stiffness: 90, damping: 8 },
            shoulderL: { eulerXYZ: { x: -1.42, y: -0.48, z: 0.22 }, stiffness: 165, damping: 12 },
            elbowL: { eulerXYZ: { x: -1.82, y: 0, z: 0 }, stiffness: 135, damping: 10 },
            wristL: { eulerXYZ: { x: 0.05, y: 0, z: 0 }, stiffness: 90, damping: 8 },
          },
          dt,
          6.5,
          obs.proprio.jointAngles,
        ),
        wristPitch: 0.05,
        wristRoll: 0,
        yieldIntent: 0.95,
        intentLabel: 'Passive Yield',
        isAttacking: false,
        attackPhase: 'idle',
        guardPose: 'boxing_high',
      };
    }

    if (
      !this.standingOnly &&
      obs.entities.opponentAlive &&
      obs.oppYielded &&
      (!obs.ownConflictWeights || obs.ownConflictWeights[4] > 0.1)
    ) {
      const guard = guards[1] ?? guards[0];
      return {
        moveVelocityXZ: { x: 0, y: 0, z: 0 },
        facingYaw,
        pelvisHeightOffset: 0,
        torsoLeanPitch: 0.05,
        torsoTwistYaw: spec.isPolearm ? -0.46 : 0,
        jointTargets: this.slewLimitJoints(
          makeGuardJoints(
            guard,
            unarmed,
            spec.hasShield,
            Boolean(spec.isPolearm),
            spec.isTwoHanded,
          ),
          dt,
          5.5,
          obs.proprio.jointAngles,
        ),
        intentLabel: 'Honoring Surrender',
        isAttacking: false,
        attackPhase: 'idle',
        guardPose: guard,
      };
    }

    if (this.standingOnly || !obs.entities.opponentAlive) {
      const guard = guards[1] ?? guards[0];
      return {
        moveVelocityXZ: { x: 0, y: 0, z: 0 },
        facingYaw,
        pelvisHeightOffset: 0,
        torsoLeanPitch: 0.05,
        torsoTwistYaw: spec.isPolearm ? -0.46 : 0,
        jointTargets: this.slewLimitJoints(
          makeGuardJoints(
            guard,
            unarmed,
            spec.hasShield,
            Boolean(spec.isPolearm),
            spec.isTwoHanded,
          ),
          dt,
          5.5,
          obs.proprio.jointAngles,
        ),
        intentLabel: this.standingOnly ? 'Balanced Stance' : 'Bout Pause',
        isAttacking: false,
        attackPhase: 'idle',
        guardPose: guard,
      };
    }

    // Cycle guards & lateral footwork direction
    this.guardTimer -= dt;
    if (this.guardTimer <= 0) {
      this.guardIndex = (this.guardIndex + 1) % guards.length;
      this.guardTimer = 1.1 + this.rand() * 1.1;
    }

    this.strafeTimer -= dt;
    if (this.strafeTimer <= 0) {
      this.strafeDir = -this.strafeDir;
      this.strafeTimer = 1.5 + this.rand() * 1.5;
    }

    const dirX = dx / dist;
    const dirZ = dz / dist;
    // Right perpendicular vector
    const rightX = -dirZ;
    const rightZ = dirX;

    // Arena edge safety pull (especially critical in Ring-Out!)
    const margin = obs.rulesetId === 'ring_out' ? 0.95 : 0.7;
    let centerPullX = 0;
    let centerPullZ = 0;
    if (Math.abs(selfPos.x) > obs.arenaBounds.halfWidth - margin) {
      centerPullX = -Math.sign(selfPos.x) * 1.45;
    }
    if (Math.abs(selfPos.z) > obs.arenaBounds.halfDepth - margin) {
      centerPullZ = -Math.sign(selfPos.z) * 1.45;
    }

    // Flanking-aware teammate separation: spread out laterally away from nearby living allies
    // so 2-3 teammates fan around the opponent instead of bunching into one spot.
    let flankPullX = 0;
    let flankPullZ = 0;
    const coPlayers = obs.coPlayers ?? obs.entities.coPlayers;
    if (coPlayers && coPlayers.length > 0) {
      for (const co of coPlayers) {
        if (!co.isAlly || !co.alive) continue;
        const ax = selfPos.x - co.worldPelvisPos.x;
        const az = selfPos.z - co.worldPelvisPos.z;
        const allyDist = Math.hypot(ax, az);
        if (allyDist < 1.85 && allyDist > 1e-3) {
          const weight = (1.85 - allyDist) / 1.85;
          const invD = 1 / allyDist;
          // Push slightly away from ally + project onto lateral flanking tangent around opponent
          const sepX = ax * invD;
          const sepZ = az * invD;
          const lateralSign = sepX * rightX + sepZ * rightZ >= 0 ? 1 : -1;
          flankPullX += (sepX * 0.55 + rightX * lateralSign * 0.85) * weight * 1.1;
          flankPullZ += (sepZ * 0.55 + rightZ * lateralSign * 0.85) * weight * 1.1;
        }
      }
      flankPullX = clamp(flankPullX, -1.2, 1.2);
      flankPullZ = clamp(flankPullZ, -1.2, 1.2);
    }

    // Reactive parry when visible opponent blade tip sweeps rapidly within striking distance
    const oppWVel = obs.entities.opponentWeaponTipVel ?? obs.entities.opponentWeaponVel;
    const oppWSpeed = oppWVel ? Math.hypot(oppWVel.x, oppWVel.y, oppWVel.z) : 0;
    if (
      !this.activeAttack &&
      this.parryTimer <= 0 &&
      obs.entities.opponentVisible &&
      oppWSpeed > 2.8 &&
      dist < spec.optimalRange + 0.65 &&
      this.rand() < 0.58
    ) {
      this.parryTimer = 0.42;
    }

    if (this.parryTimer > 0) {
      this.parryTimer -= dt;
      return {
        moveVelocityXZ: {
          x: -dirX * 0.45 + rightX * this.strafeDir * 0.35 + centerPullX + flankPullX * 0.45,
          y: 0,
          z: -dirZ * 0.45 + rightZ * this.strafeDir * 0.35 + centerPullZ + flankPullZ * 0.45,
        },
        facingYaw,
        pelvisHeightOffset: -0.04,
        torsoLeanPitch: 0.04,
        torsoTwistYaw: spec.isPolearm ? -0.46 : -0.15,
        jointTargets: this.slewLimitJoints(
          makeGuardJoints(
            'parry_high',
            unarmed,
            spec.hasShield,
            Boolean(spec.isPolearm),
            spec.isTwoHanded,
          ),
          dt,
          9.5,
          obs.proprio.jointAngles,
        ),
        intentLabel: 'Reactive Parry',
        isAttacking: false,
        attackPhase: 'idle',
        guardPose: 'parry_high',
      };
    }

    // Manage active attack state machine: windup (0.22s) -> active (0.28s) -> recovery (0.28s)
    if (this.activeAttack) {
      this.attackElapsed += dt;
      const windupDur = 0.22;
      const activeDur = 0.28;
      const totalDur = 0.78;

      let phase: 'windup' | 'active' | 'recovery' = 'windup';
      if (this.attackElapsed >= windupDur + activeDur) {
        phase = 'recovery';
      } else if (this.attackElapsed >= windupDur) {
        phase = 'active';
      }

      const pose = buildAttackPose(
        this.activeAttack,
        phase,
        spec.hasShield,
        Boolean(spec.isPolearm),
        spec.isTwoHanded,
      );

      if (this.attackElapsed >= totalDur) {
        this.activeAttack = null;
        this.attackElapsed = 0;
        this.attackCooldown = 0.45 + this.rand() * 0.55;
      }

      const attackSlewRate = phase === 'active' ? 15.5 : phase === 'windup' ? 8.5 : 6.5;
      return {
        moveVelocityXZ: {
          x: dirX * pose.lungeSpeed + centerPullX + flankPullX * 0.3,
          y: 0,
          z: dirZ * pose.lungeSpeed + centerPullZ + flankPullZ * 0.3,
        },
        facingYaw,
        pelvisHeightOffset: phase === 'active' ? -0.05 : 0,
        torsoLeanPitch: pose.torsoLeanPitch,
        torsoTwistYaw: pose.torsoTwistYaw,
        jointTargets: this.slewLimitJoints(
          pose.joints,
          dt,
          attackSlewRate,
          obs.proprio.jointAngles,
        ),
        intentLabel: pose.label,
        isAttacking: phase === 'windup' || phase === 'active',
        attackPhase: phase,
        guardPose: guards[this.guardIndex % guards.length],
      };
    }

    // Distance-aware engagement & attack selection
    this.attackCooldown = Math.max(0, this.attackCooldown - dt);
    const desiredDist = unarmed ? 0.74 : spec.optimalRange;
    const distErr = dist - desiredDist;
    const forwardSpeed = clamp(distErr * 2.1, -1.25, 1.85);
    const strafeSpeed = this.strafeDir * 0.55;

    if (this.attackCooldown <= 0 && dist < desiredDist + 0.55) {
      const r = this.rand();
      if (unarmed) {
        this.activeAttack = obs.rulesetId === 'ring_out' && r < 0.45 ? 'shove' : 'jab_cross';
      } else if (spec.isPolearm) {
        // Polearms excel at mid/long-range axial thrusts, with occasional heavy sweeping cuts
        this.activeAttack = r < 0.72 ? 'thrust' : r < 0.88 ? 'diagonal_cut' : 'shove';
      } else if (spec.isBluntWeapon) {
        // Flanged war mace favors crushing overhead & diagonal blows against armored opponents
        this.activeAttack = r < 0.55 ? 'overhead_cut' : r < 0.88 ? 'diagonal_cut' : 'shove';
      } else if (obs.rulesetId === 'hema_harnischfechten') {
        // Armored ruleset prefers thrusts to gaps & heavy shoves, with occasional cuts to test deflection
        this.activeAttack = r < 0.5 ? 'thrust' : r < 0.75 ? 'shove' : 'overhead_cut';
      } else if (obs.rulesetId === 'ring_out') {
        this.activeAttack = r < 0.45 ? 'shove' : r < 0.75 ? 'diagonal_cut' : 'thrust';
      } else {
        // Blossfechten: mix of Oberhau, Zornhau, and Stich thrusts
        this.activeAttack = r < 0.42 ? 'overhead_cut' : r < 0.75 ? 'diagonal_cut' : 'thrust';
      }
      this.attackElapsed = 0;
    }

    const currentGuard = guards[this.guardIndex % guards.length];
    return {
      moveVelocityXZ: {
        x: dirX * forwardSpeed + rightX * strafeSpeed + centerPullX + flankPullX,
        y: 0,
        z: dirZ * forwardSpeed + rightZ * strafeSpeed + centerPullZ + flankPullZ,
      },
      facingYaw,
      pelvisHeightOffset: -0.02,
      torsoLeanPitch: 0.08,
      torsoTwistYaw: spec.isPolearm ? -0.46 : 0,
      jointTargets: this.slewLimitJoints(
        makeGuardJoints(
          currentGuard,
          unarmed,
          spec.hasShield,
          Boolean(spec.isPolearm),
          spec.isTwoHanded,
        ),
        dt,
        5.5,
        obs.proprio.jointAngles,
      ),
      intentLabel: `Guard: ${currentGuard.replace('_', ' ')}`,
      isAttacking: false,
      attackPhase: 'idle',
      guardPose: currentGuard,
    };
  }
}

/**
 * ManualTestRigController:
 * Wraps an inner controller (or idle stance) and lets the user or test suite trigger exact
 * physics verification maneuvers (Overhead Cut, Thrust, Flat Slap, High-Force Shove, Parry Bind).
 */
export class ManualTestRigController implements AgentController {
  public readonly name = 'Manual Test Rig';
  private fallback: AgentController;
  private queuedManeuver: ManualManeuverId | null = null;
  private maneuverElapsed = 0;
  private manualOnly: boolean;

  constructor(fallback: AgentController, manualOnly = false) {
    this.fallback = fallback;
    this.manualOnly = manualOnly;
  }

  public setManualOnly(enabled: boolean): void {
    this.manualOnly = enabled;
  }

  public isManualOnly(): boolean {
    return this.manualOnly;
  }

  public triggerManeuver(maneuver: ManualManeuverId): void {
    this.queuedManeuver = maneuver;
    this.maneuverElapsed = 0;
  }

  public reset(): void {
    this.queuedManeuver = null;
    this.maneuverElapsed = 0;
    this.fallback.reset();
  }

  public decide(obs: Observation, dt: number): Action {
    const selfPos = obs.proprio.pelvisPos;
    const oppPos = obs.entities.opponentPelvisPos;
    const dx = oppPos.x - selfPos.x;
    const dz = oppPos.z - selfPos.z;
    const dist = Math.max(0.01, distXZ(selfPos, oppPos));
    const facingYaw = Math.atan2(dx, dz);
    const dirX = dx / dist;
    const dirZ = dz / dist;
    const spec = getWeaponSpec(obs.weaponPreset);
    const unarmed = isUnarmedPreset(obs.weaponPreset) || !obs.proprio.weaponHeld;

    if (this.queuedManeuver) {
      this.maneuverElapsed += dt;

      if (this.queuedManeuver === 'parry_bind') {
        if (this.maneuverElapsed >= 1.1) {
          this.queuedManeuver = null;
        }
        return {
          moveVelocityXZ: { x: 0, y: 0, z: 0 },
          facingYaw,
          pelvisHeightOffset: -0.04,
          torsoLeanPitch: 0.05,
          torsoTwistYaw: spec.isPolearm ? -0.46 : -0.1,
          jointTargets: makeGuardJoints(
            'parry_high',
            unarmed,
            spec.hasShield,
            Boolean(spec.isPolearm),
            spec.isTwoHanded,
          ),
          intentLabel: 'Test: High Parry Bind',
          isAttacking: false,
          attackPhase: 'idle',
          guardPose: 'parry_high',
        };
      }

      const windupDur = 0.2;
      const activeDur = 0.34;
      const totalDur = 0.85;

      let phase: 'windup' | 'active' | 'recovery' = 'windup';
      if (this.maneuverElapsed >= windupDur + activeDur) {
        phase = 'recovery';
      } else if (this.maneuverElapsed >= windupDur) {
        phase = 'active';
      }

      const attackKind: AttackKind =
        this.queuedManeuver === 'overhead_cut'
          ? 'overhead_cut'
          : this.queuedManeuver === 'thrust'
            ? 'thrust'
            : this.queuedManeuver === 'flat_slap'
              ? 'flat_slap'
              : 'shove';

      const pose = buildAttackPose(
        attackKind,
        phase,
        spec.hasShield,
        Boolean(spec.isPolearm),
        spec.isTwoHanded,
      );
      // Close distance quickly during manual test so swing connects reliably
      const desiredClose = dist > spec.optimalRange ? 2.2 : pose.lungeSpeed;

      if (this.maneuverElapsed >= totalDur) {
        this.queuedManeuver = null;
        this.maneuverElapsed = 0;
      }

      return {
        moveVelocityXZ: {
          x: dirX * desiredClose,
          y: 0,
          z: dirZ * desiredClose,
        },
        facingYaw,
        pelvisHeightOffset: phase === 'active' ? -0.05 : 0,
        torsoLeanPitch: pose.torsoLeanPitch,
        torsoTwistYaw: pose.torsoTwistYaw,
        jointTargets: pose.joints,
        intentLabel: `Test: ${pose.label}`,
        isAttacking: phase === 'windup' || phase === 'active',
        attackPhase: phase,
        guardPose: 'pflug',
      };
    }

    if (this.manualOnly) {
      // Hold athletic measure facing opponent, ready for next manual test command
      const desiredDist = spec.optimalRange * 0.96;
      const forwardSpeed = clamp((dist - desiredDist) * 1.8, -0.8, 1.2);
      return {
        moveVelocityXZ: { x: dirX * forwardSpeed, y: 0, z: dirZ * forwardSpeed },
        facingYaw,
        pelvisHeightOffset: 0,
        torsoLeanPitch: 0.06,
        torsoTwistYaw: spec.isPolearm ? -0.46 : 0,
        jointTargets: makeGuardJoints(
          unarmed ? 'boxing_high' : 'pflug',
          unarmed,
          spec.hasShield,
          Boolean(spec.isPolearm),
          spec.isTwoHanded,
        ),
        intentLabel: 'Test Rig Ready',
        isAttacking: false,
        attackPhase: 'idle',
        guardPose: unarmed ? 'boxing_high' : 'pflug',
      };
    }

    return this.fallback.decide(obs, dt);
  }
}
