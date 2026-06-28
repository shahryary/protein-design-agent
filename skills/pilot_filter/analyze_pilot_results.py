#!/usr/bin/env python3
"""
RFdiffusion Design Analyzer - CORRECTED VERSION
Works with RFdiffusion output where both target and binder are in same file
"""

import os
import sys
from pathlib import Path
import numpy as np
import json

try:
    from Bio import PDB
except ImportError:
    print("ERROR: BioPython not installed")
    print("Install with: pip install biopython --break-system-packages")
    sys.exit(1)


class RFdiffusionAnalyzer:
    """Analyze RFdiffusion designs with both target and binder in same file"""
    
    def __init__(self, target_start_res, target_end_res, hotspot_offsets, binder_len=(40, 160)):
        """
        Initialize analyzer

        Args:
            target_start_res: First residue of the CONTIG target range (e.g. 176) — must match
                           the target-chain numbering in the RFdiffusion output, not the epitope.
            target_end_res: Last residue of the contig target range (e.g. 602)
            hotspot_offsets: List of hotspot positions RELATIVE to target_start
                           e.g., if hotspot is 504 and target starts at 176, offset is 328
            binder_len: (min, max) expected binder length — used to disambiguate chains when
                        the target length doesn't match cleanly.
        """
        self.target_start_res = target_start_res
        self.target_end_res = target_end_res
        self.target_length = target_end_res - target_start_res + 1
        self.hotspot_offsets = hotspot_offsets
        self.binder_min, self.binder_max = binder_len
        self.parser = PDB.PDBParser(QUIET=True)

        print(f"Analyzer initialized:")
        print(f"  Target span: {target_start_res}-{target_end_res} ({self.target_length} residues)")
        print(f"  Hotspot offsets: {hotspot_offsets}")
        print(f"  Expected binder length: {self.binder_min}-{self.binder_max}")

    def identify_chains(self, structure):
        """
        Identify which chain is target and which is binder, robustly.

        Strategy (in order): (1) a chain whose length matches the target span; (2) otherwise
        the chain whose length falls in the binder range is the binder and the other is target;
        (3) otherwise assume the LARGER chain is the target. Works whether or not the target was
        cropped, so it no longer hard-fails when the span is set differently from the output.

        Returns: (target_chain, binder_chain, target_renumber_offset)
        """
        chains = list(structure[0].get_chains())
        if len(chains) < 2:
            return None, None, None

        info = []
        for chain in chains:
            residues = list(chain.get_residues())
            if residues:
                info.append({'chain': chain, 'id': chain.id, 'num_res': len(residues),
                             'first_res': residues[0].id[1]})
        if len(info) < 2:
            return None, None, None

        target = next((c for c in info if abs(c['num_res'] - self.target_length) <= 2), None)
        if target is None:
            binders = [c for c in info if self.binder_min <= c['num_res'] <= self.binder_max]
            if len(binders) == 1:
                binder = binders[0]
                target = next(c for c in info if c is not binder)
            else:
                target = max(info, key=lambda c: c['num_res'])   # fallback: larger = target
        binder = next(c for c in info if c is not target)
        offset = target['first_res'] - self.target_start_res
        return target['chain'], binder['chain'], offset
    
    def get_hotspot_coords(self, target_chain, renumber_offset):
        """
        Extract hotspot coordinates from target chain
        
        Args:
            target_chain: Bio.PDB chain object
            renumber_offset: Offset to apply to original residue numbers
                           (design_file_resnum = original_resnum + offset)
        
        Returns: dict mapping original hotspot numbers to coordinates
        """
        coords = {}
        
        for hotspot_offset in self.hotspot_offsets:
            # Original hotspot residue number
            original_hotspot = self.target_start_res + hotspot_offset
            
            # Residue number in design file
            design_hotspot = original_hotspot + renumber_offset
            
            # Find this residue in the chain
            for residue in target_chain:
                if residue.id[1] == design_hotspot:
                    if 'CA' in residue:
                        coords[original_hotspot] = residue['CA'].coord
                        break
        
        return coords
    
    def analyze_design(self, design_pdb):
        """
        Analyze a single design
        
        Returns dict with metrics
        """
        try:
            structure = self.parser.get_structure('design', design_pdb)
            
            # Identify target and binder chains
            target_chain, binder_chain, offset = self.identify_chains(structure)
            
            if target_chain is None or binder_chain is None:
                return None
            
            # Get hotspot coordinates from target chain (same file!)
            hotspot_coords = self.get_hotspot_coords(target_chain, offset)
            
            if len(hotspot_coords) == 0:
                return None
            
            # Analyze binder
            num_residues = len(list(binder_chain.get_residues()))
            rg = self._calc_radius_gyration(binder_chain)
            
            # Check hotspot contacts
            hotspot_contacts, min_dist, avg_dist = self._check_hotspot_contacts(
                binder_chain, hotspot_coords
            )
            
            # Count interchain clashes (exhaustive, deterministic)
            clash_count = self._count_interchain_clashes(target_chain, binder_chain)
            
            # Calculate quality score
            quality_score = self._calculate_quality_score(
                hotspot_contacts, min_dist, rg, clash_count, num_residues
            )
            
            return {
                'file': str(design_pdb),
                'num_residues': num_residues,
                'radius_gyration': float(rg),
                'hotspot_contacts': hotspot_contacts,
                'min_hotspot_dist': float(min_dist),
                'avg_hotspot_dist': float(avg_dist),
                'has_clashes': bool(clash_count),
                'clashes': clash_count,
                'quality_score': float(quality_score),
                'target_chain': target_chain.id,
                'binder_chain': binder_chain.id,
                'hotspots_found': len(hotspot_coords)
            }
        
        except Exception as e:
            print(f"Error analyzing {design_pdb}: {e}")
            return None
    
    def _calc_radius_gyration(self, chain):
        """Calculate radius of gyration"""
        coords = []
        for residue in chain:
            if 'CA' in residue:
                coords.append(residue['CA'].coord)
        
        if len(coords) < 3:
            return 999.0
        
        coords = np.array(coords)
        center = coords.mean(axis=0)
        rg = np.sqrt(np.mean(np.sum((coords - center)**2, axis=1)))
        return rg
    
    def _check_hotspot_contacts(self, binder_chain, hotspot_coords, contact_dist=8.0):
        """
        Check how many hotspots are contacted by binder
        """
        # Get all binder heavy atom coords
        binder_coords = []
        for residue in binder_chain:
            for atom in residue:
                binder_coords.append(atom.coord)
        
        if len(binder_coords) == 0:
            return 0, 999.0, 999.0
        
        binder_coords = np.array(binder_coords)
        
        # Check each hotspot
        contacted = 0
        min_dist = 999.0
        dists_to_contacted = []
        
        for hotspot_num, hotspot_coord in hotspot_coords.items():
            # Calculate distances from all binder atoms to this hotspot
            distances = np.linalg.norm(binder_coords - hotspot_coord, axis=1)
            min_dist_to_hotspot = distances.min()
            
            if min_dist_to_hotspot < min_dist:
                min_dist = min_dist_to_hotspot
            
            if min_dist_to_hotspot < contact_dist:
                contacted += 1
                dists_to_contacted.append(min_dist_to_hotspot)
        
        avg_dist = np.mean(dists_to_contacted) if dists_to_contacted else 999.0
        
        return contacted, min_dist, avg_dist
    
    def _count_interchain_clashes(self, target_chain, binder_chain, clash_dist=2.0):
        """Exhaustive, deterministic count of binder<->target heavy-atom clashes (<clash_dist Å).

        Replaces the old random-sample heuristic. Uses a KD-tree so it is O(N) and
        reproducible. Interchain only — atoms from different chains closer than ~2 Å are
        unambiguous clashes (no bonded-pair confusion).
        """
        from Bio.PDB import NeighborSearch
        t_atoms = [a for a in target_chain.get_atoms() if a.element != "H"]
        if not t_atoms:
            return 0
        ns = NeighborSearch(t_atoms)
        clashes = 0
        for a in binder_chain.get_atoms():
            if a.element == "H":
                continue
            clashes += len(ns.search(a.coord, clash_dist))
        return clashes
    
    def _calculate_quality_score(self, hotspot_contacts, min_dist, rg, clash_count, num_residues):
        """Calculate overall quality score"""
        score = 0.0
        
        # Hotspot contacts (most important)
        score += hotspot_contacts * 10
        
        # Proximity to hotspots
        score -= min_dist / 2
        
        # Compactness
        score -= rg / 5
        
        # Interchain clashes: reward clean interfaces, penalize by count
        score += 20 if clash_count == 0 else -min(clash_count, 40) * 0.5
        
        # Optimal size bonus
        if 60 <= num_residues <= 70:
            score += 10
        elif 50 <= num_residues <= 80:
            score += 5
        
        return score


def analyze_directory(analyzer, pilot_dir, pilot_name):
    """Analyze all designs in a directory"""
    print(f"\n{'='*60}")
    print(f"Analyzing {pilot_name}")
    print(f"{'='*60}")
    
    pilot_path = Path(pilot_dir)
    if not pilot_path.exists():
        print(f"ERROR: Directory not found: {pilot_dir}")
        return []
    
    pdb_files = sorted(list(pilot_path.glob("*.pdb")))
    print(f"Found {len(pdb_files)} PDB files")
    
    if len(pdb_files) == 0:
        return []
    
    results = []
    for i, pdb_file in enumerate(pdb_files):
        if i % 50 == 0:
            print(f"  Analyzing design {i+1}/{len(pdb_files)}...")
        
        metrics = analyzer.analyze_design(str(pdb_file))
        if metrics:
            results.append(metrics)
    
    print(f"Successfully analyzed {len(results)} designs")
    
    # Sort by quality score
    results.sort(key=lambda x: x['quality_score'], reverse=True)
    
    return results

# NOTE: this module is used as a library by pilot_run.py (RFdiffusionAnalyzer +
# analyze_directory). The former standalone main()/PILOT_DIRS demo (which pointed at
# hardcoded scratch paths) has been removed; configure runs via the target spec instead.
