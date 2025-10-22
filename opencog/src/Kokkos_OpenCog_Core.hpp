//@HEADER
// ************************************************************************
//
//                        Kokkos v. 4.7.99
//       Copyright (2024) National Technology & Engineering
//               Solutions of Sandia, LLC (NTESS).
//
// Under the terms of Contract DE-NA0003525 with NTESS,
// the U.S. Government retains certain rights in this software.
//
// Part of Kokkos, under the Apache License v2.0 with LLVM Exceptions.
// See https://kokkos.org/LICENSE for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//@HEADER

#ifndef KOKKOS_OPENCOG_CORE_HPP
#define KOKKOS_OPENCOG_CORE_HPP

#include <Kokkos_Core.hpp>

namespace Kokkos {
namespace OpenCog {

/// \file Kokkos_OpenCog_Core.hpp
/// \brief Core OpenCog integration with Kokkos parallel execution and memory abstraction
///
/// This file provides the fundamental abstractions for integrating OpenCog's
/// cognitive computing framework with Kokkos' performance-portable parallel 
/// execution and memory management capabilities.

/// \class AtomSpace
/// \brief Central knowledge representation database using Kokkos memory spaces
///
/// The AtomSpace serves as the primary data structure for storing knowledge
/// as atoms (nodes) and their relationships (links) using Kokkos memory 
/// abstractions for performance portability across different hardware architectures.
template<class ExecutionSpace = DefaultExecutionSpace,
         class MemorySpace = typename ExecutionSpace::memory_space>
class AtomSpace {
public:
  using execution_space = ExecutionSpace;
  using memory_space = MemorySpace;
  using device_type = typename ExecutionSpace::device_type;
  
  /// Atom types in the AtomSpace
  enum AtomType : int {
    NODE = 0,
    LINK = 1,
    CONCEPT_NODE = 2,
    PREDICATE_NODE = 3,
    INHERITANCE_LINK = 4,
    SIMILARITY_LINK = 5
  };
  
  /// Basic Atom structure
  struct Atom {
    AtomType type;
    int handle;          // Unique identifier
    double strength;     // Truth value strength
    double confidence;   // Truth value confidence
    int parent_count;    // Number of incoming links
    int child_count;     // Number of outgoing links
    
    KOKKOS_INLINE_FUNCTION
    Atom() : type(NODE), handle(-1), strength(0.0), confidence(0.0), 
             parent_count(0), child_count(0) {}
    
    KOKKOS_INLINE_FUNCTION
    Atom(AtomType t, int h, double s = 1.0, double c = 1.0) 
      : type(t), handle(h), strength(s), confidence(c), 
        parent_count(0), child_count(0) {}
  };

private:
  using atom_view_type = Kokkos::View<Atom*, memory_space>;
  using handle_view_type = Kokkos::View<int*, memory_space>;
  
  atom_view_type atoms_;
  handle_view_type free_handles_;
  int capacity_;
  int size_;
  int next_handle_;

public:
  /// Constructor
  KOKKOS_INLINE_FUNCTION
  AtomSpace(int initial_capacity = 1000) 
    : capacity_(initial_capacity), size_(0), next_handle_(0) {
    atoms_ = atom_view_type("atoms", capacity_);
    free_handles_ = handle_view_type("free_handles", capacity_);
  }
  
  /// Add an atom to the AtomSpace
  KOKKOS_INLINE_FUNCTION
  int add_atom(AtomType type, double strength = 1.0, double confidence = 1.0) {
    if (size_ >= capacity_) return -1; // AtomSpace full
    
    int handle = next_handle_++;
    atoms_(size_) = Atom(type, handle, strength, confidence);
    size_++; // Increment size after adding
    return handle;
  }
  
  /// Get atom by handle
  KOKKOS_INLINE_FUNCTION
  const Atom& get_atom(int handle) const {
    // Simple linear search - could be optimized with hash table
    for (int i = 0; i < size_; ++i) {
      if (atoms_(i).handle == handle) {
        return atoms_(i);
      }
    }
    // Return invalid atom if not found
    static Atom invalid_atom;
    return invalid_atom;
  }
  
  /// Get current size
  KOKKOS_INLINE_FUNCTION
  int size() const { return size_; }
  
  /// Get capacity
  KOKKOS_INLINE_FUNCTION
  int capacity() const { return capacity_; }
  
  /// Access to underlying atom view for parallel operations
  KOKKOS_INLINE_FUNCTION
  const atom_view_type& get_atoms_view() const { return atoms_; }
};

/// \class CognitiveEvaluator
/// \brief Base class for cognitive evaluators that operate on AtomSpace
///
/// Evaluators perform operations on atoms in the AtomSpace and can be
/// parallelized using Kokkos execution policies.
template<class ExecutionSpace = DefaultExecutionSpace>
class CognitiveEvaluator {
public:
  using execution_space = ExecutionSpace;
  
  /// Evaluate atoms in parallel
  template<class AtomSpaceType>
  void evaluate_parallel(const AtomSpaceType& atomspace) {
    const auto& atoms = atomspace.get_atoms_view();
    const int num_atoms = atomspace.size();
    
    Kokkos::parallel_for("CognitiveEvaluator::evaluate", 
      Kokkos::RangePolicy<execution_space>(0, num_atoms),
      KOKKOS_LAMBDA(const int i) {
        // Basic evaluation - can be overridden in derived classes
        evaluate_atom(atoms(i));
      });
  }
  
protected:
  /// Override in derived classes for specific evaluation logic
  KOKKOS_INLINE_FUNCTION
  virtual void evaluate_atom(const typename AtomSpace<ExecutionSpace>::Atom& atom) const {
    // Default implementation - update truth values based on simple heuristics
    // This would be replaced with actual cognitive algorithms
  }
};

/// \class PLNInference
/// \brief Probabilistic Logic Networks inference engine
///
/// Implements parallel probabilistic inference using Kokkos for performance
template<class ExecutionSpace = DefaultExecutionSpace>
class PLNInference : public CognitiveEvaluator<ExecutionSpace> {
private:
  using base_type = CognitiveEvaluator<ExecutionSpace>;
  using atom_type = typename AtomSpace<ExecutionSpace>::Atom;
  
public:
  /// Perform parallel inference on inheritance relationships
  template<class AtomSpaceType>
  void infer_inheritance(const AtomSpaceType& atomspace) {
    const auto& atoms = atomspace.get_atoms_view();
    const int num_atoms = atomspace.size();
    
    Kokkos::parallel_for("PLNInference::infer_inheritance",
      Kokkos::RangePolicy<ExecutionSpace>(0, num_atoms),
      KOKKOS_LAMBDA(const int i) {
        const atom_type& atom = atoms(i);
        if (atom.type == AtomSpace<ExecutionSpace>::INHERITANCE_LINK) {
          // Perform inheritance inference
          inference_step(atom);
        }
      });
  }

private:
  KOKKOS_INLINE_FUNCTION
  void inference_step(const atom_type& link_atom) const {
    // Simple inheritance strength calculation
    // In real implementation, this would use proper PLN formulas
    double new_strength = link_atom.strength * 0.9; // Simple decay
    double new_confidence = link_atom.confidence * 0.95;
    
    // Update would happen here in actual implementation
  }
};

} // namespace OpenCog
} // namespace Kokkos

#endif // KOKKOS_OPENCOG_CORE_HPP