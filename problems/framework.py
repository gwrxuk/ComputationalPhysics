"""
Problem Framework
=================

Core framework for defining, categorizing, and solving computational
physics problems with standardized interfaces and quality assurance.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable, Dict, List, Optional, Tuple, Type
import numpy as np
from numpy.typing import NDArray


class DifficultyLevel(Enum):
    """
    Problem difficulty classification following graduate curriculum standards.
    
    INTRODUCTORY: Upper undergraduate level (senior thesis)
    INTERMEDIATE: First-year graduate level (qualifying exam)
    ADVANCED: Research-level (dissertation quality)
    EXPERT: Publication-ready complexity
    """
    INTRODUCTORY = auto()
    INTERMEDIATE = auto()
    ADVANCED = auto()
    EXPERT = auto()


class ProblemCategory(Enum):
    """Primary physics domain categories."""
    QUANTUM_MECHANICS = "quantum"
    CLASSICAL_MECHANICS = "classical"
    STATISTICAL_MECHANICS = "statistical"
    ELECTRODYNAMICS = "electrodynamics"
    CONDENSED_MATTER = "condensed_matter"
    COMPUTATIONAL_METHODS = "methods"


@dataclass
class ProblemMetadata:
    """
    Complete metadata for a physics problem.
    
    Attributes:
        title: Descriptive problem title
        category: Primary physics domain
        secondary_tags: Additional topic tags for cross-referencing
        difficulty: Difficulty level classification
        prerequisites: Required background knowledge
        references: Academic references and citations
        estimated_time: Expected solution time in hours
    """
    title: str
    category: ProblemCategory
    secondary_tags: List[str]
    difficulty: DifficultyLevel
    prerequisites: List[str] = field(default_factory=list)
    references: List[str] = field(default_factory=list)
    estimated_time: float = 2.0  # hours


@dataclass
class SolutionResult:
    """
    Container for problem solution with validation.
    
    Attributes:
        data: Primary numerical results
        analytical: Analytical comparison if available
        convergence: Convergence metrics
        error_estimate: Numerical error bounds
        metadata: Additional solution information
    """
    data: Dict[str, NDArray[np.floating]]
    analytical: Optional[Dict[str, NDArray[np.floating]]] = None
    convergence: Optional[Dict[str, float]] = None
    error_estimate: Optional[float] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def validate(self, tolerance: float = 1e-6) -> bool:
        """Validate numerical solution against analytical if available."""
        if self.analytical is None:
            return True
        
        for key in self.data:
            if key in self.analytical:
                numerical = self.data[key]
                analytical = self.analytical[key]
                if not np.allclose(numerical, analytical, rtol=tolerance):
                    return False
        return True


class PhysicsProblem(ABC):
    """
    Abstract base class for computational physics problems.
    
    Every problem must implement:
    - problem_statement(): Returns formatted problem description
    - solve(): Computes numerical solution
    - visualize(): Generates publication-quality figures
    
    Optional overrides:
    - analytical_solution(): Closed-form solution for validation
    - parameter_study(): Systematic parameter variation analysis
    """
    
    @property
    @abstractmethod
    def metadata(self) -> ProblemMetadata:
        """Return problem metadata for cataloging."""
        pass
    
    @abstractmethod
    def problem_statement(self) -> str:
        """
        Return complete problem statement.
        
        Should include:
        - Physical context and motivation
        - Mathematical formulation
        - Specific questions to answer
        - Expected deliverables
        """
        pass
    
    @abstractmethod
    def solve(self, **params) -> SolutionResult:
        """
        Compute numerical solution.
        
        Args:
            **params: Problem-specific parameters
            
        Returns:
            SolutionResult with numerical data and validation
        """
        pass
    
    @abstractmethod
    def visualize(
        self, 
        result: SolutionResult,
        save_path: Optional[str] = None
    ) -> None:
        """
        Generate visualization of solution.
        
        Args:
            result: Solution to visualize
            save_path: Optional path to save figure
        """
        pass
    
    def analytical_solution(self, **params) -> Optional[Dict[str, NDArray]]:
        """Override to provide analytical comparison."""
        return None
    
    def parameter_study(
        self,
        param_name: str,
        param_range: NDArray,
        **fixed_params
    ) -> Dict[str, NDArray]:
        """
        Perform systematic parameter variation study.
        
        Args:
            param_name: Parameter to vary
            param_range: Array of parameter values
            **fixed_params: Other parameters held fixed
            
        Returns:
            Dictionary mapping observables to parameter-dependent values
        """
        results = []
        for param_value in param_range:
            params = {**fixed_params, param_name: param_value}
            result = self.solve(**params)
            results.append(result)
        return {"parameter": param_range, "results": results}
    
    def convergence_analysis(
        self,
        resolution_range: List[int],
        **params
    ) -> Tuple[NDArray, NDArray]:
        """
        Analyze numerical convergence with resolution.
        
        Returns:
            Tuple of (resolutions, errors)
        """
        if self.analytical_solution(**params) is None:
            raise ValueError("Convergence analysis requires analytical solution")
        
        errors = []
        analytical = self.analytical_solution(**params)
        
        for resolution in resolution_range:
            params_with_res = {**params, "resolution": resolution}
            result = self.solve(**params_with_res)
            
            # Compute L2 error norm
            key = list(result.data.keys())[0]
            if key in analytical:
                error = np.sqrt(np.mean((result.data[key] - analytical[key])**2))
                errors.append(error)
        
        return np.array(resolution_range), np.array(errors)


class ProblemRegistry:
    """
    Central registry for all physics problems.
    
    Enables discovery, categorization, and systematic access to problems.
    """
    
    _problems: Dict[str, Type[PhysicsProblem]] = {}
    
    @classmethod
    def register(cls, problem_class: Type[PhysicsProblem]) -> Type[PhysicsProblem]:
        """Decorator to register a problem class."""
        # Create temporary instance to get metadata
        cls._problems[problem_class.__name__] = problem_class
        return problem_class
    
    @classmethod
    def get(cls, name: str) -> Type[PhysicsProblem]:
        """Retrieve problem class by name."""
        return cls._problems[name]
    
    @classmethod
    def list_by_category(cls, category: ProblemCategory) -> List[str]:
        """List all problems in a category."""
        result = []
        for name, problem_class in cls._problems.items():
            instance = problem_class()
            if instance.metadata.category == category:
                result.append(name)
        return result
    
    @classmethod
    def list_by_difficulty(cls, difficulty: DifficultyLevel) -> List[str]:
        """List all problems at a difficulty level."""
        result = []
        for name, problem_class in cls._problems.items():
            instance = problem_class()
            if instance.metadata.difficulty == difficulty:
                result.append(name)
        return result
    
    @classmethod
    def catalog(cls) -> str:
        """Generate formatted catalog of all problems."""
        lines = ["=" * 60, "COMPUTATIONAL PHYSICS PROBLEM CATALOG", "=" * 60, ""]
        
        # Group by category
        by_category: Dict[ProblemCategory, List[Tuple[str, ProblemMetadata]]] = {}
        
        for name, problem_class in cls._problems.items():
            instance = problem_class()
            meta = instance.metadata
            if meta.category not in by_category:
                by_category[meta.category] = []
            by_category[meta.category].append((name, meta))
        
        for category in ProblemCategory:
            if category in by_category:
                lines.append(f"\n{category.value.upper()}")
                lines.append("-" * 40)
                
                for name, meta in by_category[category]:
                    difficulty_str = meta.difficulty.name.lower()
                    lines.append(f"  [{difficulty_str}] {meta.title}")
                    lines.append(f"      Tags: {', '.join(meta.secondary_tags)}")
        
        return "\n".join(lines)

