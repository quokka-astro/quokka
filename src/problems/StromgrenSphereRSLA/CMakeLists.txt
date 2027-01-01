# Uses the JAFF network photoionization_H_caseB (here generated with jaff-chemistry/jaff#229).
if(AMReX_SPACEDIM EQUAL 3)
  quokka_add_problem(JOB_NAME StromgrenSphereRSLA)
endif()
