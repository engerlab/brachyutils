from pydantic import BaseModel, Field, computed_field
from numpy.typing import ArrayLike
from typing import List, Tuple, Dict, Literal

class Config_Catheter_Rotation(BaseModel):
    """
    ### Purpose:
    - Configuration for angled catheter generation. This will be used in angled_catheter_pairs().

    ### Attributes:
    - `x_angle_max`  : half-wdith angle away from normal rotating around y axis (degrees);
    sweeps -x_angle_max to +x_angle_max. 0 means parallel to normal, 90 means perpendicular to normal.
    - `x_angle_step` : x angle increment (degrees)
    - `y_angle_max`   : half-width angle away from normal rotating around x axis (degrees);
    sweeps -y_angle_max to +y_angle_max.
    - `y_angle_step`  : ap angle increment (degrees)
    """
    x_angle_max: float = Field(default=0, description="  half-wdith angle away from normal rotating around y axis (degrees);\
sweeps -x_angle_max to +x_angle_max. 0 means parallel to normal, 90 means perpendicular to normal.")
    x_angle_step: float = Field(default=0, description="right-left angle increment (degrees)")
    y_angle_max: float = Field(default=0, description="half-width angle away from normal rotating around x axis (degrees); \
sweeps -y_angle_max to +y_angle_max.")
    y_angle_step: float = Field(default=0, description="anterior-posterior (ap) angle increment (degrees)")

    @computed_field
    def is_angled(self) -> bool:
        return (
            self.x_angle_max > 0
            or self.y_angle_max > 0)

class Decision_Plane(BaseModel):
    r"""
    ### Purpose:
    - An object to store decision plane attributes. This will be returned by obb_planes()
    
    ### Attributes:
    - `depth`: int := The order of this decision plane. starts from zero.
    - `origin`: ArrayLike:= The center of the decision plane in world coordinates. len = 3.
    - `normal`: ArrayLike:= The normal of the decision plane in world coordinates. len = 3.
    - `transform`: ArrayLike:= The transform from matrix between world axis to the plane's local axis.
    size 4 x 4
    - `extents`: ArrayLike:= The full length of the sides of the plane.
    """
    model_config={"arbitrary_types_allowed":True}
    depth: int = Field(..., description="The order of this decision plane. starts from zero.")
    origin: ArrayLike = Field(..., description="The center of the decision plane in \
world coordinates. len = 3.")
    normal: ArrayLike = Field(..., description="The normal of the decision plane in world coordinates. len = 3.")
    transform: ArrayLike = Field(..., description="The transform from matrix between world axis to the plane's local axis.\
size 4 x 4")
    extents: ArrayLike = Field(..., description="The full length of the sides of the plane.")
    segment_lines: List[Tuple] = Field(default=None, description="The list of the segments lines that departure \
from this plane.")

class Config_ClusterBox(BaseModel):
    r"""
    ### Purpose:
    - Configuration for the cluster box generation.
    
    ### Attributes:
    - `num_physical_catheters`: int := the number of physical catheters to be inserted.
        provide a single int for equality or [low, high] for a range.
    - `dose_grid_spacing`: float := The spacing of the dose grid in mm used for DVH evaluation.
        Note the optimization dose grid is set in the Optimization Config.
    - `box_rotation_deg`: float := the rotation angle of the catheter box around the right left (X) axis (degrees).
    - `insertion_point_spacing_mm`: float := the spacing between adjacent catheter insertion points on the bottom plane (mm).
    - `num_decision_planes`: int := the number of decision planes to be defined in the catheter box.
    - `config_catheter_rotation`: Dict[str, Config_Catheter_Rotation] | Config_Catheter_Rotation | None := The angle configuartion for each insertion point. If a single Config_Catheter_Rotation is provided, it will be applied to all insertion points. If None, the default Config_Catheter_Rotation() will be applied to all insertion points.
    - `oar_collision_margin_mm`: float := the collision margin between catheter segments and organs at risk (OARs) (mm).
    - `segment_collision_margin_mm`: float := the collision margin between catheter segments (mm). Measured as center of the catheter segments.
    - `box_margin_mm`: float := The margin between the box boundaries and the OARs
    - `generation_mode`: Literal["tree", "cvt"] := The mode of generating the catheter box. 
    'tree' mode generates a tree structure of segments on a grid according to `insesrtion_point_spacing_mm`,
    while 'cvt' mode uses Centroidal Voronoi Tessellation to generate segments.
    """
    num_physical_catheters: int | List[int] = Field(default=1, description="the number of physical \
catheters to be inserted. Provide a single int for equality or [low, high] for a range.")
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
    oar_collision_margin_mm: float = Field(default=5, description="the collision margin between \
catheter segments and organs at risk (OARs) (mm).")
    segment_collision_margin_mm: float = Field(default=5, description="the collision margin between \
catheter segments (mm). Measured as center of the catheter segments.")
    box_margin_mm: float | List[float] = Field(default=0, description="The margin between the box boundaries and the OARs")
    generation_mode: Literal["tree", "cvt"] = Field("cvt", description="The mode of generating the catheter box. \
'tree' mode generates a tree structure of segments on a grid according to `insesrtion_point_spacing_mm`, \
while 'cvt' mode uses Centroidal Voronoi Tessellation to generate segments.")
    cvt_iters: int = Field(default=60, description="The number of iterations for the CVT algorithm.")
    max_snap_candidates: int = Field(default=30, description="The maximum number of snap candidates for each segment.")
    drop_incomplete_chains: bool = Field(default=False, description="Whether to drop incomplete chains of segments.")

    def model_post_init(self, __context):
        if isinstance(self.num_physical_catheters, list):
            if len(self.num_physical_catheters) != 2:
                raise ValueError("The number of physical catheters should either\
be a single int specifying the max or a list of two ints specifying the min and max")
        if self.generation_mode == "cvt":
            assert (isinstance(self.num_physical_catheters, int) and self.num_physical_catheters > 0,
                    "Number of physical catheters must be a positive integer")
        if isinstance(self.box_margin_mm, float):
            self.box_margin_mm = [self.box_margin_mm] * 3
        if isinstance(self.box_margin_mm, list):
            if len(self.box_margin_mm) != 3:
                raise ValueError("Box margin list must have exactly 3 elements")
            for i in range(3):
                if self.box_margin_mm[i] < 0:
                    raise ValueError("Box margin must be non-negative")
        return self
