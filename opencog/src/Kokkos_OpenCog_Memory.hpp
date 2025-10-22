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

#ifndef KOKKOS_OPENCOG_MEMORY_HPP
#define KOKKOS_OPENCOG_MEMORY_HPP

#include <Kokkos_Core.hpp>
#include "Kokkos_OpenCog_Core.hpp"

namespace Kokkos {
namespace OpenCog {

/// \file Kokkos_OpenCog_Memory.hpp
/// \brief Memory management abstractions for OpenCog using Kokkos memory spaces
///
/// This file provides specialized memory management for cognitive computing
/// workloads, optimizing for different types of cognitive data structures
/// and access patterns.

/// \class CognitiveMemorySpace
/// \brief Specialized memory space for cognitive computing workloads
///
/// Provides simplified memory management for cognitive data structures
/// using Kokkos Views for performance portability
template<class MemorySpace = Kokkos::DefaultExecutionSpace::memory_space>
class CognitiveMemorySpace {
public:
  using memory_space = MemorySpace;
  using execution_space = typename memory_space::execution_space;
  
  /// Memory categories for different types of cognitive data
  enum PoolType {
    HOT_ATOMS,      ///< Frequently accessed atoms
    COLD_ATOMS,     ///< Infrequently accessed atoms  
    WORKING_MEMORY, ///< Temporary computation data
    LONG_TERM_MEMORY ///< Persistent knowledge base
  };

public:
  /// Constructor
  CognitiveMemorySpace() {}
  
  /// Allocate view for atoms with specified access pattern
  template<class T>
  Kokkos::View<T*, memory_space> allocate_view(size_t count, const std::string& label, 
                                              PoolType pool_type = HOT_ATOMS) {
    return Kokkos::View<T*, memory_space>(label, count);
  }
};

/// \class AtomTable
/// \brief High-performance atom storage with Kokkos memory optimization
///
/// Provides a hash table implementation for atoms using Kokkos Views
/// with optimized memory layout for cognitive computing access patterns
template<class ExecutionSpace = Kokkos::DefaultExecutionSpace>
class AtomTable {
public:
  using execution_space = ExecutionSpace;
  using memory_space = typename ExecutionSpace::memory_space;
  using atom_type = typename AtomSpace<ExecutionSpace>::Atom;
  
private:
  using atom_view_type = Kokkos::View<atom_type*, memory_space>;
  using hash_view_type = Kokkos::View<int*, memory_space>;
  using bucket_view_type = Kokkos::View<int*, memory_space>;
  
  atom_view_type atoms_;
  hash_view_type hash_table_;
  bucket_view_type next_in_bucket_;
  int capacity_;
  int size_;
  int hash_size_;
  
  static constexpr int EMPTY_SLOT = -1;

public:
  /// Constructor
  AtomTable(int capacity = 10000) 
    : capacity_(capacity), size_(0), hash_size_(capacity * 2) {
    atoms_ = atom_view_type("atoms", capacity_);
    hash_table_ = hash_view_type("hash_table", hash_size_);
    next_in_bucket_ = bucket_view_type("next_in_bucket", capacity_);
    
    // Initialize hash table to empty
    Kokkos::parallel_for("AtomTable::init_hash",
      Kokkos::RangePolicy<execution_space>(0, hash_size_),
      KOKKOS_LAMBDA(const int i) {
        hash_table_(i) = EMPTY_SLOT;
      });
      
    Kokkos::parallel_for("AtomTable::init_buckets",
      Kokkos::RangePolicy<execution_space>(0, capacity_),
      KOKKOS_LAMBDA(const int i) {
        next_in_bucket_(i) = EMPTY_SLOT;
      });
  }
  
  /// Hash function for atom handles
  KOKKOS_INLINE_FUNCTION
  int hash_function(int handle) const {
    return handle % hash_size_;
  }
  
  /// Insert atom (host function)
  int insert_atom(const atom_type& atom) {
    if (size_ >= capacity_) return -1;
    
    int index = size_++;
    int hash_val = hash_function(atom.handle);
    
    // Copy atom to device
    auto atoms_host = Kokkos::create_mirror_view(atoms_);
    atoms_host(index) = atom;
    Kokkos::deep_copy(atoms_, atoms_host);
    
    // Update hash table on device
    Kokkos::parallel_for("AtomTable::insert",
      Kokkos::RangePolicy<execution_space>(0, 1),
      KOKKOS_LAMBDA(const int) {
        // Chain in hash table
        next_in_bucket_(index) = hash_table_(hash_val);
        hash_table_(hash_val) = index;
      });
    
    return index;
  }
  
  /// Find atom by handle (parallel search)
  template<class ResultView>
  void find_atom_parallel(int handle, const ResultView& result) const {
    int hash_val = hash_function(handle);
    
    Kokkos::parallel_for("AtomTable::find",
      Kokkos::RangePolicy<execution_space>(0, 1),
      KOKKOS_LAMBDA(const int) {
        int current = hash_table_(hash_val);
        result(0) = EMPTY_SLOT;
        
        while (current != EMPTY_SLOT) {
          if (atoms_(current).handle == handle) {
            result(0) = current;
            break;
          }
          current = next_in_bucket_(current);
        }
      });
  }
  
  /// Get atom by index
  KOKKOS_INLINE_FUNCTION
  const atom_type& operator[](int index) const {
    return atoms_(index);
  }
  
  /// Get current size
  KOKKOS_INLINE_FUNCTION
  int size() const { return size_; }
  
  /// Access to underlying view for parallel operations
  KOKKOS_INLINE_FUNCTION
  const atom_view_type& get_atoms_view() const { return atoms_; }
};

/// \class CognitiveWorkspace
/// \brief Workspace for cognitive computations using Kokkos Views
///
/// Provides workspace for cognitive algorithms using standard Kokkos Views
/// for performance portability across different execution spaces
template<class ExecutionSpace = Kokkos::DefaultExecutionSpace>
class CognitiveWorkspace {
public:
  using execution_space = ExecutionSpace;
  using memory_space = typename ExecutionSpace::memory_space;
  
private:
  CognitiveMemorySpace<memory_space> memory_manager_;
  size_t workspace_size_;
  
public:
  /// Constructor
  CognitiveWorkspace(size_t size = 1024 * 1024) // 1MB default
    : workspace_size_(size) {}
  
  /// Allocate persistent workspace memory
  template<class T>
  Kokkos::View<T*, memory_space> allocate_workspace(size_t count) {
    return Kokkos::View<T*, memory_space>("cognitive_workspace", count);
  }
  
  /// Get memory manager
  CognitiveMemorySpace<memory_space>& memory_manager() {
    return memory_manager_;
  }
};

} // namespace OpenCog
} // namespace Kokkos

#endif // KOKKOS_OPENCOG_MEMORY_HPP