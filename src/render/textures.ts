// 100% procedural CanvasTexture generators (stone floor, brushed steel, wood grain, contact shadow)

import * as THREE from 'three';

export interface ProceduralTextureSet {
  stoneAlbedo: THREE.CanvasTexture;
  stoneBump: THREE.CanvasTexture;
  woodAlbedo: THREE.CanvasTexture;
  woodBump: THREE.CanvasTexture;
  steelRoughness: THREE.CanvasTexture;
  contactShadow: THREE.CanvasTexture;
  dispose(): void;
}

export function createProceduralTextures(maxAnisotropy: number): ProceduralTextureSet {
  // 1. Stone courtyard / fencing salle tiles
  const stoneCanvas = document.createElement('canvas');
  stoneCanvas.width = 512;
  stoneCanvas.height = 512;
  const sCtx = stoneCanvas.getContext('2d')!;

  sCtx.fillStyle = '#333942';
  sCtx.fillRect(0, 0, 512, 512);

  // Subtle multi-tone limestone tiles
  const tileSize = 128;
  for (let ty = 0; ty < 4; ty++) {
    for (let tx = 0; tx < 4; tx++) {
      const shade = 48 + ((tx * 17 + ty * 31) % 14);
      sCtx.fillStyle = `rgb(${shade + 4}, ${shade + 7}, ${shade + 12})`;
      sCtx.fillRect(tx * tileSize + 3, ty * tileSize + 3, tileSize - 6, tileSize - 6);

      // Subtle mineral grain
      for (let i = 0; i < 60; i++) {
        const rx = tx * tileSize + 6 + ((i * 73 + tx * 29) % (tileSize - 12));
        const ry = ty * tileSize + 6 + ((i * 41 + ty * 53) % (tileSize - 12));
        const alpha = 0.04 + ((i % 5) * 0.012);
        sCtx.fillStyle = i % 2 === 0 ? `rgba(255,255,255,${alpha})` : `rgba(0,0,0,${alpha})`;
        sCtx.fillRect(rx, ry, 3, 2);
      }
    }
  }
  // Grout seams
  sCtx.strokeStyle = '#22262c';
  sCtx.lineWidth = 4;
  for (let i = 0; i <= 4; i++) {
    sCtx.beginPath();
    sCtx.moveTo(i * tileSize, 0);
    sCtx.lineTo(i * tileSize, 512);
    sCtx.stroke();
    sCtx.beginPath();
    sCtx.moveTo(0, i * tileSize);
    sCtx.lineTo(512, i * tileSize);
    sCtx.stroke();
  }

  const stoneAlbedo = new THREE.CanvasTexture(stoneCanvas);
  stoneAlbedo.colorSpace = THREE.SRGBColorSpace;
  stoneAlbedo.wrapS = THREE.RepeatWrapping;
  stoneAlbedo.wrapT = THREE.RepeatWrapping;
  stoneAlbedo.repeat.set(10, 10);
  stoneAlbedo.anisotropy = maxAnisotropy;

  // Stone bump map (linear)
  const stoneBumpCanvas = document.createElement('canvas');
  stoneBumpCanvas.width = 256;
  stoneBumpCanvas.height = 256;
  const sbCtx = stoneBumpCanvas.getContext('2d')!;
  sbCtx.fillStyle = '#909090';
  sbCtx.fillRect(0, 0, 256, 256);
  sbCtx.strokeStyle = '#202020';
  sbCtx.lineWidth = 4;
  for (let i = 0; i <= 4; i++) {
    sbCtx.beginPath();
    sbCtx.moveTo(i * 64, 0);
    sbCtx.lineTo(i * 64, 256);
    sbCtx.stroke();
    sbCtx.beginPath();
    sbCtx.moveTo(0, i * 64);
    sbCtx.lineTo(256, i * 64);
    sbCtx.stroke();
  }
  const stoneBump = new THREE.CanvasTexture(stoneBumpCanvas);
  stoneBump.wrapS = THREE.RepeatWrapping;
  stoneBump.wrapT = THREE.RepeatWrapping;
  stoneBump.repeat.set(10, 10);
  stoneBump.anisotropy = maxAnisotropy;

  // 2. Oak Wood Planks (for crates, barrels, tavern table)
  const woodCanvas = document.createElement('canvas');
  woodCanvas.width = 256;
  woodCanvas.height = 256;
  const wCtx = woodCanvas.getContext('2d')!;
  wCtx.fillStyle = '#7e5a3a';
  wCtx.fillRect(0, 0, 256, 256);

  for (let y = 0; y < 256; y += 2) {
    const wave = Math.sin(y * 0.14) * 10 + ((y * 19) % 9);
    const r = Math.min(255, Math.max(40, 122 + Math.round(wave)));
    const g = Math.min(255, Math.max(30, 86 + Math.round(wave * 0.75)));
    const b = Math.min(255, Math.max(20, 54 + Math.round(wave * 0.5)));
    wCtx.fillStyle = `rgb(${r},${g},${b})`;
    wCtx.fillRect(0, y, 256, 2);
  }
  wCtx.strokeStyle = '#3c2918';
  wCtx.lineWidth = 3;
  for (let p = 1; p < 4; p++) {
    wCtx.beginPath();
    wCtx.moveTo(0, p * 64);
    wCtx.lineTo(256, p * 64);
    wCtx.stroke();
  }
  const woodAlbedo = new THREE.CanvasTexture(woodCanvas);
  woodAlbedo.colorSpace = THREE.SRGBColorSpace;
  woodAlbedo.wrapS = THREE.RepeatWrapping;
  woodAlbedo.wrapT = THREE.RepeatWrapping;
  woodAlbedo.anisotropy = maxAnisotropy;

  const woodBump = new THREE.CanvasTexture(woodCanvas);
  woodBump.wrapS = THREE.RepeatWrapping;
  woodBump.wrapT = THREE.RepeatWrapping;

  // 3. Brushed Steel Roughness Map
  const steelCanvas = document.createElement('canvas');
  steelCanvas.width = 128;
  steelCanvas.height = 128;
  const stCtx = steelCanvas.getContext('2d')!;
  stCtx.fillStyle = '#484848';
  stCtx.fillRect(0, 0, 128, 128);
  for (let x = 0; x < 128; x++) {
    const v = 42 + ((x * 29) % 34);
    stCtx.fillStyle = `rgb(${v},${v},${v})`;
    stCtx.fillRect(x, 0, 1, 128);
  }
  const steelRoughness = new THREE.CanvasTexture(steelCanvas);
  steelRoughness.wrapS = THREE.RepeatWrapping;
  steelRoughness.wrapT = THREE.RepeatWrapping;

  // 4. Soft Radial Contact Shadow Disc
  const shadowCanvas = document.createElement('canvas');
  shadowCanvas.width = 128;
  shadowCanvas.height = 128;
  const shCtx = shadowCanvas.getContext('2d')!;
  const grad = shCtx.createRadialGradient(64, 64, 4, 64, 64, 62);
  grad.addColorStop(0, 'rgba(8, 10, 14, 0.72)');
  grad.addColorStop(0.55, 'rgba(8, 10, 14, 0.34)');
  grad.addColorStop(1, 'rgba(8, 10, 14, 0.0)');
  shCtx.fillStyle = grad;
  shCtx.fillRect(0, 0, 128, 128);
  const contactShadow = new THREE.CanvasTexture(shadowCanvas);

  return {
    stoneAlbedo,
    stoneBump,
    woodAlbedo,
    woodBump,
    steelRoughness,
    contactShadow,
    dispose() {
      stoneAlbedo.dispose();
      stoneBump.dispose();
      woodAlbedo.dispose();
      woodBump.dispose();
      steelRoughness.dispose();
      contactShadow.dispose();
    },
  };
}
