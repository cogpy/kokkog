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

#include <gtest/gtest.h>
#include <Kokkos_Core.hpp>
#include "../src/Kokkos_OpenCog.hpp"

namespace Test {

class TestOpenCogAtomSpace : public ::testing::Test {
protected:
  void SetUp() override {
    // Test setup if needed
  }
  
  void TearDown() override {
    // Test cleanup if needed  
  }
};

TEST_F(TestOpenCogAtomSpace, AtomSpaceConstruction) {
  Kokkos::OpenCog::AtomSpace<> atomspace(100);
  
  EXPECT_EQ(atomspace.size(), 0);
  EXPECT_EQ(atomspace.capacity(), 100);
}

TEST_F(TestOpenCogAtomSpace, AddAtoms) {
  Kokkos::OpenCog::AtomSpace<> atomspace(100);
  
  // Add concept node
  int handle1 = atomspace.add_atom(
    Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE, 0.9, 0.8);
  
  EXPECT_NE(handle1, -1);
  EXPECT_EQ(atomspace.size(), 1);
  
  // Add inheritance link
  int handle2 = atomspace.add_atom(
    Kokkos::OpenCog::AtomSpace<>::INHERITANCE_LINK, 0.75, 0.85);
    
  EXPECT_NE(handle2, -1);
  EXPECT_EQ(atomspace.size(), 2);
  EXPECT_NE(handle1, handle2);
}

TEST_F(TestOpenCogAtomSpace, AtomRetrieval) {
  Kokkos::OpenCog::AtomSpace<> atomspace(100);
  
  // Add an atom
  int handle = atomspace.add_atom(
    Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE, 0.9, 0.8);
    
  // Retrieve the atom
  const auto& atom = atomspace.get_atom(handle);
  
  EXPECT_EQ(atom.type, Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE);
  EXPECT_EQ(atom.handle, handle);
  EXPECT_DOUBLE_EQ(atom.strength, 0.9);
  EXPECT_DOUBLE_EQ(atom.confidence, 0.8);
}

TEST_F(TestOpenCogAtomSpace, AtomSpaceCapacity) {
  const int capacity = 10;
  Kokkos::OpenCog::AtomSpace<> atomspace(capacity);
  
  // Fill to capacity
  for (int i = 0; i < capacity; ++i) {
    int handle = atomspace.add_atom(
      Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE);
    EXPECT_NE(handle, -1);
  }
  
  EXPECT_EQ(atomspace.size(), capacity);
  
  // Try to add beyond capacity
  int overflow_handle = atomspace.add_atom(
    Kokkos::OpenCog::AtomSpace<>::CONCEPT_NODE);
  EXPECT_EQ(overflow_handle, -1);
}

TEST_F(TestOpenCogAtomSpace, DefaultAtomValues) {
  Kokkos::OpenCog::AtomSpace<> atomspace(100);
  
  // Add atom with default values
  int handle = atomspace.add_atom(
    Kokkos::OpenCog::AtomSpace<>::PREDICATE_NODE);
    
  const auto& atom = atomspace.get_atom(handle);
  
  EXPECT_EQ(atom.type, Kokkos::OpenCog::AtomSpace<>::PREDICATE_NODE);
  EXPECT_DOUBLE_EQ(atom.strength, 1.0);
  EXPECT_DOUBLE_EQ(atom.confidence, 1.0);
  EXPECT_EQ(atom.parent_count, 0);
  EXPECT_EQ(atom.child_count, 0);
}

#ifdef KOKKOS_ENABLE_SERIAL  
TEST_F(TestOpenCogAtomSpace, SerialExecution) {
  Kokkos::OpenCog::AtomSpace<Kokkos::Serial> serial_atomspace(50);
  
  int handle = serial_atomspace.add_atom(
    Kokkos::OpenCog::AtomSpace<Kokkos::Serial>::SIMILARITY_LINK, 0.6, 0.7);
    
  EXPECT_NE(handle, -1);
  EXPECT_EQ(serial_atomspace.size(), 1);
  
  const auto& atom = serial_atomspace.get_atom(handle);
  EXPECT_EQ(atom.type, Kokkos::OpenCog::AtomSpace<Kokkos::Serial>::SIMILARITY_LINK);
}
#endif

#ifdef KOKKOS_ENABLE_OPENMP
TEST_F(TestOpenCogAtomSpace, OpenMPExecution) {
  Kokkos::OpenCog::AtomSpace<Kokkos::OpenMP> omp_atomspace(50);
  
  int handle = omp_atomspace.add_atom(
    Kokkos::OpenCog::AtomSpace<Kokkos::OpenMP>::INHERITANCE_LINK, 0.8, 0.9);
    
  EXPECT_NE(handle, -1);
  EXPECT_EQ(omp_atomspace.size(), 1);
}
#endif

} // namespace Test

int main(int argc, char* argv[]) {
  Kokkos::initialize(argc, argv);
  
  ::testing::InitGoogleTest(&argc, argv);
  int result = RUN_ALL_TESTS();
  
  Kokkos::finalize();
  return result;
}