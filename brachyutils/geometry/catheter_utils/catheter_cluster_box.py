from pathlib import Path
from pydantic import BaseModel, ConfigDict, computed_field, Field, field_validator
from typing import Dict, List, Union, Tuple, Literal
import numpy as np
import trimesh
from collections import defaultdict

from brachyutils.geometry.catheter_utils.catheter_table import CatheterTable, Catheter
from brachyutils.geometry.catheter_utils.config_cathgen import Config_Catheter_Rotation, Decision_Plane
from brachyutils.geometry.catheter_utils.catheter_cluster_box_utils import (
    generate_candidate_segments,
    decision_planes_to_ply,
    segment_lines_to_ply,
    TupleKeyDict, find_colliding_pairs,
    get_angles
    )
from brachyutils.geometry.catheter_utils.cvt_candidate_segments import (
    generate_candidate_segments_cvt,
    add_cvt_chain,
    _max_catheters,
)

class Segment(BaseModel):
    r"""
    ### Purpose:
    - Represents a single catheter trajectory segment between a departure point and a landing point.
    In 'cvt' mode it is a whole chain: a polyline that can bend at intermediate points.
    - Used to group candidate catheter paths within a shared insertion point cluster.

    ### Attributes:
    - index: int := the index of the segment within its cluster.
    - cluster_name_id: str := identifier for the cluster that this segment belongs to. 
    The format is (SegmentCluster.depth, SegmentCluster.index+1)
    - line: List[List[float]] := the points of the segment in patient coordinates, ordered from
      departure to landing. At least two 3D points; more than two for a bent (merged) segment.
    """
    
    index:int = Field(..., description="The index of the segment in its cluster")
    cluster_name_id: str = Field(..., description="The cluster that this segment stems from")
    line:List[List[float]] = Field(..., description="The points of the segment, from departure \
to landing, in patients coordinates.")
    # these attributes will be set and used later when interacting with the optimization model.
    catheter_name_id:int = None
    x_angle: float = Field(None, description="Angle of this segment rotating around Y axis\
with respect to the normal of its decision plane.")
    y_angle: float = Field(None, description="Angle of this segment rotating around X axis\
    with respect to the normal of its decision plane.")
    def model_post_init(self, __context):
        if len(self.line) < 2:
            raise ValueError(f"Line attribute must have a start and endpoint \
for {self.name_id}")

    @computed_field
    @property
    def name_id(self) -> str:
        r"""
        The unique identifier for this Segment. The format is
        ({SegmentCluster.depth}, {SegmentCluster.index+1})_{Segment.index+1}
        """
        return f"{self.cluster_name_id}_{self.index+1}"


class SegmentCluster(BaseModel):
    r"""
    ### Purpose:
    - A class to represent a cluster of segments for each catheter insertion position.
    This is useful for case where we are optimizing multiple catheter trajectories
    for the same insertion point.
    
    ### Attributes:
    - depth: int := the depth of the segment cluster. Clusters can be lead to other clusters like a tree structure.
    The depth of the root cluster is 0, the depth of its children is 1, and so on.
    - segment_dict: Dict[int, Segment] := a dictionary of segments inside the cluster.
    The key is the catheter index, and the value is the Segment object.
    """
    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        validate_assignment=True,)
    index: int
    depth: int = Field(default=0)
    segment_dict: Dict[int, Segment] = Field(default=None)

    @field_validator('depth')
    @classmethod
    def validate_depth(cls, v):
        if v < 0:
            raise ValueError("Depth must be a non-negative integer")
        return v

    @computed_field
    @property
    def insert_position(self) -> np.ndarray:
        return self.segment_dict[0].line[0]

    @computed_field
    @property
    def name_id(self) -> str:
        return f"({self.depth},{self.index+1})"

    @computed_field
    @property
    def catheter_name_ids(self) -> List[str]:
        cath_name_ids = []
        for segment in self.segment_dict.values():
            cath_name_ids.append(segment.catheter_name_id)
        return cath_name_ids

    def __iter__(self):
        for segment in self.segment_dict.values():
            yield segment

    def __len__(self):
        return len(self.segment_dict)

    def __getitem__(self, indices: int | slice | str) -> Segment | Dict[int, Segment]:
        r"""
        ### Purpose:
        - To get a subset of the segments in this cluster.
        
        ### Inputs:
        - `indicies`: int | slice | str := Depending on the input type, return the following. 
            - `int`: Get a single segment by its index in this cluster.
            - `slice`: Get a set of segments by their range of indicies.
            - `str`: Get a single segment by its name_id. The segment name_id is of the format:
            ({SegmentCluster.depth}, {SegmentCluster.index+1})_{Segment.index+1}
        """
        if isinstance(indices, int):
            return self.segment_dict[indices]
        elif isinstance(indices, str):
            cluster_name_id, segment_index_plus_1 = indices.split("_")
            if cluster_name_id != self.name_id:
                raise ValueError(f"Wrong cluster is being queried. This is cluster {self.name_id}\
but {cluster_name_id} was requested.")
            return self.segment_dict[int(segment_index_plus_1)-1]
        elif isinstance(indices, slice):
            segments_sub_dict = defaultdict(Segment)
            indices = list(range(*indices.indices(len(self.segment_dict))))
            for i in indices:
                segments_sub_dict[i] = list(self.segment_dict.values())[i]
            return segments_sub_dict
        else:
            raise ValueError("indicies format is not correct.")

class ClusterBox(BaseModel):
    r"""
    ### Purpose:
    - A class to represent the bounding box where candidate catheter trajectories
    are defined.

    ### Attributes:
    - num_physical_catheters: int := the number of physical catheters to be inserted.
    - structure_dict: Dict[str, Trimesh] := a dictionary of structures to be considered
    for catheter trajectory optimization.
    - box_rotation_deg: float := the rotation angle of the catheter box around the right left (X) axis (degrees).
    This value should be less than 45 degrees.
    - insertion_point_spacing_mm: float := the spacing between adjacent catheter insertion
    points on the bottom plane (mm).
    - num_decision_planes: int := the number of decision planes to be defined in the 
    catheter box. All insertion points and landing points must be on the decision planes.
    At least there are 2 planes: inferior plane and superior plane.
    - config_catheter_rotation: Dict[str, Config_Catheter_Rotation] | Config_Catheter_Rotation | None: The angle configuartion
    for each insertion point. If a single Config_Catheter_Rotation is provided, it will be 
    applied to all insertion points. If None, the default Config_Catheter_Rotation() 
    will be applied to all insertion points.
    - oar_collision_margin_mm: float := the collision margin between catheter segments and
    organs at risk (OARs) (mm).
    - segment_collision_margin_mm: float := the collision margin between catheter segments (mm).
    Measured at the center of the line segments. Note that the catheters have a radius of 1 mm.
    - target_structure_names:  List[str] := "The list of the names of the target structures;
    Usually CTV or PTV.")  
    """
    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        validate_assignment=True,)
    # # Mandatory attributes
    structure_dict: Dict[str, trimesh.Trimesh] = Field(..., description="a dictionary of \
structures to be considered for catheter trajectory optimization.")
    target_structure_names: List[str] = Field(..., description="The list of the names of the target \
structures; Usually CTV or PTV.")
    # # Attributes with defaults.
    num_physical_catheters: int = Field(default=1, gt=0, description="the number of physical \
catheters to be inserted.")
    dose_grid_spacing: float | List[float] = Field(default=3.0, description="The spacing of the dose grid in mm \
used for DVH evaluation. Note the optimization dose grid is set in the Optimization Config.")
    box_rotation_deg: float = Field(default=0, description="the rotation angle of the catheter box \
around the right left (X) axis (degrees).")
    insertion_point_spacing_mm: float = Field(default=10, description="the spacing between adjacent \
catheter insertion points on the bottom plane (mm).")
    num_decision_planes: int = Field(default=2, description="the number of decision planes to be \
defined in the catheter box.")
    config_catheter_rotation: Dict[str, Config_Catheter_Rotation] | Config_Catheter_Rotation | None = Field(
        default=None,
        description="The angle configuartion for each insertion point. \
If a single Config_Catheter_Rotation is provided, it will be applied to all \
insertion points. If None, the default Config_Catheter_Rotation() will be applied \
to all insertion points.")
    oar_collision_margin_mm: float = Field(default=0, description="the collision margin between \
catheter segments and organs at risk (OARs) (mm).")
    segment_collision_margin_mm: float = Field(default=5, description="the collision margin between \
catheter segments (mm). Measured as center of the catheter segments.")
    box_margin_mm: float | List[float] = Field(default=0, description="The margin between the box boundaries and the OARs")
    generation_mode: Literal["tree", "cvt"] = Field("tree", description="The mode of generating the catheter box. \
'tree' mode generates a tree structure of segments on a grid according to `insesrtion_point_spacing_mm`, \
while 'cvt' mode uses Centroidal Voronoi Tessellation to generate segments. In 'cvt' mode \
the segments of a chain are merged into one segment, i.e. one bendy catheter.")
    cvt_iters: int = Field(default=100, description="The number of iterations for the CVT algorithm.")
    max_snap_candidates: int = Field(default=10, description="The maximum number of snap candidates for each segment.")
    drop_incomplete_chains: bool = Field(default=False, description="Whether to drop incomplete chains of segments.")
    # # internal attributes
    cluster_dict: Dict[str, SegmentCluster] = Field(default=None)
    # index of a segment in the box, when we get all segments
    # the keys are the depth, cluster index, segment index
    _cached_segment_dict: TupleKeyDict = None
    _cached_catheter_table: CatheterTable = None
    # planes, meshes and angle config kept from CVT generation, used by add_catheter()
    _cvt_context: dict = None

    _plane_dict: Dict[str, Decision_Plane]

    def model_post_init(self, __context):
        r"""
        ### Purpose:
        - To validate and generate the segment clusters for the catheter box 
        after the object is initialized.
        
        ### Steps:
        1. Generate the segment clusters for the catheter box based on the user defined attributes.
        2. Ensure the number of physical catheters is less than the number of insertion points.
        """
        if self.generation_mode == "tree":
            # # Initialize the catheter box 
            # # based on the structure dict, box rotation angle, insertion point spacing 
            _, self._plane_dict = generate_candidate_segments(
                mesh_dict=self.structure_dict,
                insertion_point_spacing_mm=self.insertion_point_spacing_mm,
                oar_danger_dist_mm=self.oar_collision_margin_mm,
                target_structure_names=self.target_structure_names,
                Config_Catheter_Rotation=self.config_catheter_rotation,
                bb_box_rotation_deg=self.box_rotation_deg,
                bb_num_planes=self.num_decision_planes,
                bb_margin_mm = self.box_margin_mm,
            )
        elif self.generation_mode == "cvt":
            self._cvt_context = {}
            _, self._plane_dict = generate_candidate_segments_cvt(
                context_out=self._cvt_context,
                mesh_dict=self.structure_dict,
                insertion_point_spacing_mm=self.insertion_point_spacing_mm,
                oar_danger_dist_mm=self.oar_collision_margin_mm,
                target_structure_names=self.target_structure_names,
                Config_Catheter_Rotation=self.config_catheter_rotation,
                bb_box_rotation_deg=self.box_rotation_deg,
                bb_num_planes=self.num_decision_planes,
                bb_margin_mm = self.box_margin_mm,
                # # CVT specific parameters
                num_physical_catheters=self.num_physical_catheters,
                cvt_iters=self.cvt_iters,
                max_snap_candidates=self.max_snap_candidates,
                drop_incomplete_chains=self.drop_incomplete_chains,
            )
        # # get the segment clusters and segments from plane dict.
        self.cluster_dict = get_clusters_from_planes(plane_dict=self._plane_dict)
        if self.generation_mode == "cvt":
            self.cluster_dict = merge_chain_clusters(
                cluster_dict=self.cluster_dict,
                plane_normal=self._plane_dict[min(self._plane_dict)].normal,
            )
            # the request may have been capped by the capacity of the box
            if self.cluster_dict:
                self.num_physical_catheters = len(self.cluster_dict)
        return self

    @property
    def max_num_catheters(self) -> int:
        r"""
        ### Purpose:
        - Estimated maximum number of catheters that fit in the box (cvt mode only), at
        the current insertion_point_spacing_mm. It is the hex packing count of the
        OAR-free target area on the tightest decision plane.
        """
        if not self._cvt_context:
            raise NotImplementedError("The capacity is only available for generation_mode='cvt'.")
        return _max_catheters(self._cvt_context["plane_samples"], self.insertion_point_spacing_mm)

    def add_catheter(
        self, seed: int | None = None
        ) -> Literal["added", "capacity is reached", "no valid placement found"]:
        r"""
        ### Purpose:
        - To insert one more catheter. Same as add_catheters(1).
        """
        return self.add_catheters(1, seed=seed)

    def add_catheters(
        self, n: int, seed: int | None = None
        ) -> Literal["added", "capacity is reached", "no valid placement found"]:
        r"""
        ### Purpose:
        - To insert n more catheter chains into the free space left by the existing chains
        (cvt mode only). Either all n are inserted or the box is left unchanged.

        ### Inputs:
        - n: int := the number of catheters to add.
        - seed: int | None := seed for the CVT sampling. Defaults to the number of catheters
        present when each chain is generated.

        ### Outputs:
        - "added" if n catheters were added.
        - "capacity is reached" if the total would exceed max_num_catheters.
        - "no valid placement found" if the total is within max_num_catheters, but the
        search could not place all n catheters.

        ### Side effects:
        - On success, adds n depth 0 clusters to cluster_dict, then updates
        num_physical_catheters and clears the cached segment dict and catheter table.
        """
        if n < 1:
            raise ValueError("n must be a positive integer.")
        if self.generation_mode != "cvt":
            raise NotImplementedError("Adding catheters is only implemented for generation_mode='cvt'.")
        if not self._cvt_context:
            raise RuntimeError("The CVT context is missing; build the box with generation_mode='cvt'.")
        if len(self.cluster_dict) + n > self.max_num_catheters:
            return "capacity is reached"
        existing_chains = [
            list(next(iter(cluster.segment_dict.values())).line) for cluster in self.cluster_dict.values()
        ]
        new_chains = []
        for _ in range(n):
            chain = add_cvt_chain(
                ctx=self._cvt_context,
                existing_chains=existing_chains,
                insertion_point_spacing_mm=self.insertion_point_spacing_mm,
                segment_collision_margin_mm=self.segment_collision_margin_mm,
                cvt_iters=self.cvt_iters,
                max_snap_candidates=self.max_snap_candidates,
                seed=len(existing_chains) if seed is None else seed,
            )
            if chain is None:
                return "no valid placement found"
            new_chains.append(chain)
            existing_chains.append(chain.tolist())

        next_index = max((cluster.index for cluster in self.cluster_dict.values()), default=-1) + 1
        plane_normal = self._plane_dict[min(self._plane_dict)].normal
        for index, chain in enumerate(new_chains, start=next_index):
            cluster = SegmentCluster(index=index, depth=0)
            x_angle, y_angle = get_angles([chain[0], chain[-1]], plane_normal)
            cluster.segment_dict = {0: Segment(
                cluster_name_id=cluster.name_id,
                index=0,
                line=chain.tolist(),
                x_angle=x_angle,
                y_angle=y_angle,
            )}
            self.cluster_dict[cluster.name_id] = cluster
        self._cached_segment_dict = None
        self._cached_catheter_table = None
        self.num_physical_catheters = len(self.cluster_dict)
        return "added"

    @computed_field
    @property
    def catheter_table(self) -> CatheterTable:
        r"""
        ### Purpose:
        - To generate a catheter table object from all the segments in the catheter box.
        This will be used for dose rate generation and dose optimization.
        """
        if self._cached_catheter_table is not None:
            return self._cached_catheter_table
        else:
            all_catheters = []
            for idx, segment in enumerate(self.all_segments_list):
                # in cvt mode the segment is a whole chain, so the catheter is bendy
                catheter = Catheter(
                    index=idx,
                    digitization_points=segment.line[::-1]
                )
                segment.catheter_name_id = catheter.name_id
                all_catheters.append(catheter)

            self._cached_catheter_table = CatheterTable(
                catheters_dict=all_catheters
            )
            return self._cached_catheter_table

    @computed_field
    def all_segments_dict(self) -> TupleKeyDict:
        r"""
        ###  Purpose:
        - To return a dictionary with all the catheter segments gathered from all the clusters.
        The keys are [depth][cluster index][segment index]
        """
        if self._cached_segment_dict is not None:
            return TupleKeyDict(self._cached_segment_dict)
        else:
            self._cached_segment_dict = {} #defaultdict(Segment)
            for cluster in self.cluster_dict.values():
                for segment in cluster.segment_dict.values():
                    self._cached_segment_dict[(cluster.depth, cluster.index, segment.index)] = segment
            return TupleKeyDict(self._cached_segment_dict)

    @ computed_field
    def all_segments_list(self) -> List[Segment]:
        return list(self.all_segments_dict.values())

    @computed_field
    def num_segments(self) -> int:
        return len(self.all_segments_list)

    def __iter__(self):
        for cluster in self.cluster_dict.values():
            yield cluster

    def __len__(self):
        return len(self.cluster_dict)

    def __getitem__(
        self,
        indices: int | slice | str) -> Union[
            Segment, Dict[str, Segment], TupleKeyDict
        ]:
        r"""
        ### Purpose:
        - To get the right segments based on the indices provided.
        If you want a specific cluster, use cluster_dict

        ### Inputs:
        - indices: int | slice | str := The indices could be in many forms:
            1. [str] : Will return the segment if the string matches
            "({cluster.depth},{cluster.index+1})_{segment.index+1}".
            2. [int]: This will get you all the segments with cluster.depth == indices
            3. [int][int]: This will get you all the segments at cluster.depth, cluster.index == indices
            4. [int][int][int]: This will get you a single segment at
            cluster.depth, cluster.index, segment.index == indices
            5. [slice]: This will get you all the segments with cluster.depth in indices
            6. [slice][slice]: This will get you all the segments with cluster.depth, cluster.index in indices
            7. [slice][slice][slice]: This will get you all the segments with
            cluster.depth, cluster.index, segment.index in indices

        ### Outputs:
        - Either a single Segment or a dictionary of Segments where keys are:
            ({cluster.depth}, {cluster.index}, {segment.index+})
        """
        if isinstance(indices, str):
            # Return the segment described by the string.
            depth_cluster, segment = indices.split("_")
            depth, cluster = depth_cluster.split("(")[-1].split(")")[0].split(",")
            depth, cluster, segment = int(depth), int(cluster)-1, int(segment)-1
            found_segment =  self.all_segments_dict[(depth,cluster,segment)]
            return found_segment
        else:
            return self.all_segments_dict[indices]
                        
    def get_colliding_segments(self) -> List[Tuple[Segment]]:
        r"""
        ### Purpose:
        - To find colliding segments. The segments that are eligible for collision check satisfy
        the following requirements:
        1. They do not share the same insert point.
        2. They are not on the same change of segments (No parent-child collisions).
        
        ### Inputs:
        - self.all_segments_list
        - self.segment_collision_margin_mm
        
        ### Outputs:
        - colliding_segments: List[Tuple[Segment]]: List of colliding segment pairs.
        """
        # collisions are checked between the straight pieces of each segment
        all_departure_points, all_landing_points, owners = [], [], []
        for segment_index, segment in enumerate(self.all_segments_list):
            for start, end in zip(segment.line[:-1], segment.line[1:]):
                all_departure_points.append(start)
                all_landing_points.append(end)
                owners.append(segment_index)
        all_departure_points = np.array(all_departure_points, dtype=np.float32)
        all_landing_points = np.array(all_landing_points, dtype=np.float32)

        colliding_pair_indicies, dists, pa, pb = find_colliding_pairs(
            starts=all_departure_points,
            ends=all_landing_points,
            danger_mm=self.segment_collision_margin_mm,)
        owner_pairs = dict.fromkeys(
            tuple(sorted((owners[i], owners[j])))
            for i, j in colliding_pair_indicies
            if owners[i] != owners[j]
        )
        return [
            (self.all_segments_list[i], self.all_segments_list[j])
            for i, j in owner_pairs
        ]

    def get_parent_segments(
        self,
        cluster_name_id: str,
        parents_found:List[Segment]=None,
        ) -> List[Segment]:
        r"""
        ### Purpose:
        - To get all the parent segments of a specific cluster in the catheter box.
        The parent segments are the segments that are on the same chain of segments
        leading to the root cluster. This function looks for parents recursively.

        ### Inputs:
        - cluster_name_id: str := The string in the format (cluster.depth, cluster_index+1)
        - parents_found: List[Segment] := The list of parents founds at an earlier iteration.
        """
        this_cluster = self.cluster_dict[cluster_name_id]
        if this_cluster.depth == 0:
            return parents_found
        if parents_found is None:
            parents_found = []
        shallower_segments = list(self[this_cluster.depth-1].values())
        for possible_parent_segment in shallower_segments:
            if this_cluster.insert_position == possible_parent_segment.line[-1]:
                parents_found.append(possible_parent_segment)
                return self.get_parent_segments(
                    possible_parent_segment.cluster_name_id,
                    parents_found=parents_found
                )


    def to_ply(self, out_ply_dir:str | Path):
        r"""
        Write the planes and the segment to .PLY files for visualization
        """
        # write the planes to ply
        decision_planes_to_ply(
            out_ply_dir=out_ply_dir,
            decision_plane_dict=self._plane_dict
        )
        segment_lines_to_ply(
            out_ply_dir=out_ply_dir,
            point_pairs=[seg.line for seg in self.all_segments_list]
        )

    def get_cluster_by_insert_position(
        self,
        insert_position: np.typing.ArrayLike) -> SegmentCluster | None:
        r"""
        ### Purpose:
        - Given an insert point, it will return a cluster based on the
        insertion point of that cluster.

        ### Inputs:
        - insert_position := The coordinates of the insert point. must have length of 3
        
        ### Outputs:
        - out_cluster: SegmentCluster
        If cluster was not found it returns None
        """
        for cluster in self.cluster_dict.values():
            if np.all(cluster.insert_position == insert_position):
                return cluster

    def get_catheters_on_chain(
        self,
        insert_position: np.typing.ArrayLike,
        catheter_table: CatheterTable,
        catheters_on_chain:List[Catheter] = None) -> List[Catheter]:
        r"""
        ### Purpose:
        - To recursively get the activated catheters in a cluster and its childern.
        There can only be one activated catheter in a single cluster. Activated
        catheters have a non-zero `channel_total_time`.
        
        - Exit condition: If cluster described by that insertion point is None,
        this function returns the catheters_on_chain

        ### Inputs:
        - insert_position := The insertion point for segment cluster with at most 1 activated catheter.
        - catheters_on_chain := The list of the activated catheters from this 
        cluster and its childern.
        
        ### Outputs:
        - catheters_on_chain := filled with that one active catheter!
        """
        if catheters_on_chain is None:
            catheters_on_chain = []
        cluster = self.get_cluster_by_insert_position(insert_position=insert_position)
        if cluster is None:
            return catheters_on_chain
        active_cath_count = 0

        for catheter in catheter_table.get_catheters_by_ids(
            cluster.catheter_name_ids):
            if self.generation_mode != "cvt":
                if catheter.channel_total_time == 0:
                    continue
            active_cath_count += 1
            catheters_on_chain.append(catheter)

        if active_cath_count > 1:
            raise ValueError(f"More than 1 active catheter in cluster {cluster.name_id}\
    something's horribly wrong!")
        if active_cath_count == 0:
            return catheters_on_chain

        return self.get_catheters_on_chain(
            insert_position=catheter.digitization_points[0],
            catheter_table=catheter_table,
            catheters_on_chain=catheters_on_chain,)

def get_clusters_from_planes(
    plane_dict:Dict[int, Decision_Plane]) -> Dict[str, SegmentCluster]:
    r"""
    ### Purpose:
    - This function creates segment clusters from plane dictionaries that have been filled
    with segments.
    """
    cluster_dict = defaultdict(SegmentCluster)
    for plane in plane_dict.values():
        if plane.depth == len(plane_dict) - 1:
            break 
        all_insert_positions = [p0 for p0, _ in plane.segment_lines]
        idx = sorted(np.unique(all_insert_positions, axis=0, return_index=True)[1])
        idx = idx + [len(all_insert_positions)]
        for i, j in enumerate(idx):
            if j == idx[-1]:
                break
            cluster = SegmentCluster(
                index=i,
                depth=plane.depth,
            )
            segment_dict = defaultdict()
            # Avoid clusters that have no valid segments
            # segments can be removed due to collision with 
            # oars or falling out of a landing plane.
            segments_in_a_cluster = plane.segment_lines[j:idx[i+1]]
            if len(segments_in_a_cluster) == 0:
                continue
            for k, line in enumerate(segments_in_a_cluster):
                angles = get_angles(line, plane.normal)
                segment_dict[k] = Segment(
                    cluster_name_id=cluster.name_id,
                    index=k,
                    line=line,
                    x_angle=angles[0],
                    y_angle=angles[1],
                    )
            cluster.segment_dict = segment_dict
            cluster_dict[cluster.name_id] = cluster
    return cluster_dict

def merge_chain_clusters(
    cluster_dict: Dict[str, SegmentCluster],
    plane_normal: np.typing.ArrayLike,
    ) -> Dict[str, SegmentCluster]:
    r"""
    ### Purpose:
    - To merge the segments of each chain into one segment. Only valid for unbranched
    chains (cvt mode), where each cluster holds exactly one segment.

    ### Inputs:
    - cluster_dict := clusters returned by get_clusters_from_planes().
    - plane_normal := normal of the first decision plane, used for the segment angles.

    ### Outputs:
    - merged_cluster_dict := one depth 0 cluster per chain. The angles of its segment are
    those of the straight line from the insertion point to the last landing point.
    """
    next_segments = {
        (cluster.depth, tuple(cluster.insert_position)): cluster[0]
        for cluster in cluster_dict.values()
    }
    merged_cluster_dict = {}
    for cluster in cluster_dict.values():
        if cluster.depth != 0:
            continue
        line = list(cluster[0].line)
        depth = 1
        while (depth, tuple(line[-1])) in next_segments:
            line.append(next_segments[(depth, tuple(line[-1]))].line[-1])
            depth += 1
        x_angle, y_angle = get_angles([line[0], line[-1]], plane_normal)
        segment = Segment(
            cluster_name_id=cluster.name_id,
            index=0,
            line=line,
            x_angle=x_angle,
            y_angle=y_angle,
        )
        merged_cluster_dict[cluster.name_id] = SegmentCluster(
            index=cluster.index,
            depth=0,
            segment_dict={0: segment},
        )
    return merged_cluster_dict