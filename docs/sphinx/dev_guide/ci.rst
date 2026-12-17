.. ##
.. ## Copyright (c) Lawrence Livermore National Security, LLC and other
.. ## RAJA Project Developers. See top-level LICENSE and COPYRIGHT
.. ## files for dates and other details. No copyright assignment is required
.. ## to contribute to RAJA.
.. ##
.. ## SPDX-License-Identifier: (BSD-3-Clause)
.. ##

.. _ci-label:

************************************
Continuous Integration (CI) Testing
************************************

.. important:: * All CI checks must pass before a pull request can be merged.
               * The status (running and pass/fail) for all checks can be 
                 viewed by clicking the appropriate link in the **checks** 
                 section of a GitHub pull request.

The RAJA project uses two CI tools to run tests:

  * **GitHub Actions** runs builds and tests for Linux, Windows, and MacOS 
    environments using compilers in container images maintained in the 
    `RADIUSS Docker Project <https://github.com/LLNL/radiuss-docker>`_.
    While we do some GPU builds on GitHub Actions for CUDA, HIP, and SYCL, 
    RAJA tests are only run for CPU-only builds. The current set of builds 
    run on GitHub Actions can be seen by looking at the 
    ``RAJA/.github/workflows/build.yml`` file. The ``RAJA/Dockerfile`` file 
    contains the CMake options used to generate the build environment for 
    each of the builds.

  * **GitLab** instance in the Collaboration Zone (CZ) of the Livermore 
    Computing (LC) Center runs builds and tests on LC platforms using
    software stacks (compilers, etc.) important to many RAJA user applications.
    GitLab build configurations are more complex than GitHub Actions; they 
    will be described in detail in :ref:`gitlab_ci-label`. 

These tools integrate with the RAJA GitHub project and automatically run RAJA 
builds and tests when a PR is created and when changes are pushed to a PR 
branch or one of our protected branches `main` and `develop`.

The following sections describe basic elements of the operation of the CI tools.

.. _gitlab_ci-label:

=========
GitLab CI
=========

The GitLab CI instance used by the RAJA project lives in the Livermore 
Computing (LC) Collaboration Zone (CZ). It runs builds and tests using 
machine and compiler environments important to RAJA user applications at LLNL.

Constraints
-----------

LC security policies constrain how projects can run GitLab CI on LC platforms.
Specifically, policies require that all members of a GitHub project be members 
of the LLNL GitHub organization and have two-factor authentication 
enabled on their GitHub accounts. When these requirements are satisfied, 
GitLab on the LC CZ can mirror a GitHub project and trigger GitLab CI when
changes are made to the GitHub repo. If the requirements are not met, LC 
GitLab CI checks will not run. This implies, for example, that GitLab CI will 
not run an LLNL organization project for a PR made from a fork of the project 
repo by someone not in the LLNL organization. 

For a compliant LLNL GitHub project like RAJA, auto-mirroring of the 
GitHub repo to LC GitLab is done every 30 minutes or so, triggering builds and
tests on new changes pushed to the RAJA GitHub project. If you have access to 
LC platforms, you can learn more about `LC GitLab mirroring <https://lc.llnl.gov/confluence/pages/viewpage.action?pageId=662832265>`_.

.. important:: **GitLab CI will not run for a PR branch on a fork of the RAJA 
               repo.** The RAJA project manually manages contributions made 
               on forks of the RAJA repo using the procedure described in 
               :ref:`contributing-label`.

.. _gitlab_ci_workflow-label:

GitLab CI (LC) Testing Workflow
--------------------------------------

The figure below shows the sequence of steps in the RAJA GitLab CI testing 
process. More details about these steps will appear in the in later sections:

  #. A *mirror* of the RAJA GitHub repo is updated in the RAJA LC CZ GitLab 
     project automatically (approximately every 30 minutes).

     .. note:: There may be a delay in the mirroring, since it is not 
               synchronous with changes to the RAJA GitHub project.

  #. GitLab launches CI test pipelines for any new changes made to the 
     ``develop`` or ``main`` branches or any non-fork PR branch. While 
     running, the execution and pass/fail status may be viewed and monitored 
     in the GitLab CI GUI or in the RAJA GitHub project checks section of a PR.

  #. For each platform and compiler combination,
     `Spack <https://github.com/spack/spack>`_ builds RAJA dependencies and
     generates a configuration in the form of a CMake cache file, or 
     *host-config* file.

  #. A host-config file is passed to CMake, which configures a RAJA build 
     space.  Then, RAJA and its tests are compiled.

  #. Next, the RAJA tests are run.

  #. When test pipelines complete, results are reported to GitLab.

  #. Lastly, GitLab reports to GitHub indicating the status of checks there.

.. figure:: ./figures/RAJA-Gitlab-Workflow2.png

   The main steps in the RAJA GitLab CI testing workflow are shown in the 
   figure. This process is triggered when a developer makes a PR on the 
   GitHub project or whenever changes are pushed to the source branch of a PR.

Next, we describe the roles that external projects and files in the RAJA repo 
play in the RAJA GitLab CI workflow.

.. _gitlab_ci_depend-label:

GitLab CI Testing Dependencies (specific to LC CZ)
---------------------------------------------------

RAJA GitLab CI testing depends on several other projects that we develop
collaboratively with other projects. These include

  * `RADIUSS Shared CI <https://github.com/LLNL/radiuss-shared-ci>`_,
    a centralized framework for software testing with GitLab CI on LC
    machines. The project is developed on GitHub and is mirrored to the LC
    CZ GitLab instance. As of v2025.12.0, RADIUSS Shared CI provides
    reusable GitLab CI Components (requires GitLab 17.0+).
  * `Spack <https://github.com/spack/spack>`_, a multi-platform package 
    manager that builds and installs HPC software stacks.
  * `RADIUSS Spack Configs <https://github.com/LLNL/radiuss-spack-configs>`_, a
    collection of Spack compiler and package configurations used by Spack to
    generate build configurations. The build configurations are specific to
    LLNL LC platforms. Spack packages for multiple projects are maintained in
    this project. Shared RADIUSS CI jobs and the ``rad-bat`` build-and-test
    utility are also hosted by this project. RADIUSS Spack Configs is a
    submodule in RAJA that lives in ``RAJA/scripts/radiuss-spack-configs/``.

The relationships among these dependencies in a project that uses them is
described in the `RADIUSS Shared CI User Guide <https://radiuss-shared-ci.readthedocs.io/en/woptim-isolate-jobs/sphinx/user_guide/how_to.html#leverage-spack>`_ along with information about
how the framework works and how to set up a project to use it.

.. note:: For detailed information about the GitLab CI Components architecture
   and migration from the traditional include-based configuration, see the
   `RADIUSS Shared CI Components Migration Guide
   <https://radiuss-shared-ci.readthedocs.io/en/latest/sphinx/user_guide/components_migration.html>`_.

.. important:: The RAJA Spack package is maintained in the `RADIUSS Spack
   Configs <https://github.com/LLNL/radiuss-spack-configs>`_ project. After
   packages are updated there, they are pushed to the Spack repo on GitHub via
   a pull request.

The remainder of this section describes files in the RAJA repo that are
used to configure and customize the shared CI framework specifically for the 
RAJA project.

.. _gitlab_ci_files-label:

GitLab CI Testing Files (specific to LC CZ)
--------------------------------------------

RAJA's top-level CI configuration, machine job definitions, ``rad-bat``
configuration, maintained host-configs, and project build adapter work
together to support LC GitLab CI testing.

Briefly, these files play the following roles in GitLab CI testing:

  * The `RAJA/.gitlab-ci.yml
    <https://github.com/LLNL/RAJA/tree/develop/.gitlab-ci.yml>`_ file is the
    top-level file for GitLab CI configuration. It uses GitLab CI Components
    (requires GitLab 17.0+) from the RADIUSS Shared CI project. It defines
    variables used throughout the CI configuration such as GitHub project name
    and organization, service user account name, and includes components for
    machine-specific pipelines and utilities.
  * The `RAJA/.rad-bat.json
    <https://github.com/LLNL/RAJA/tree/develop/.rad-bat.json>`_ file pins the
    Spack and ``spack-packages`` revisions and defines RAJA's project-specific
    build command. It also declares how an optional ``CAMP_REFERENCE`` value
    becomes a Spack dependency constraint during refresh.
  * The `RAJA/.gitlab <https://github.com/LLNL/RAJA/tree/develop/.gitlab>`_
    directory contains RAJA-specific CI configuration files:

    * ``.gitlab/custom-jobs.yml`` - Job templates for child pipelines, created
      and customized by the project based on templates from RADIUSS Shared CI.
    * ``.gitlab/custom-variables.yml`` - Machine-specific allocation variables
      and build configurations, created and customized by the project based on
      templates from RADIUSS Shared CI.

  * The `RAJA/.gitlab/jobs
    <https://github.com/LLNL/RAJA/tree/develop/.gitlab/jobs>`_ directory
    contains files defining RAJA specific jobs per machine. These files are
    appended to the list of shared CI jobs provided by `RADIUSS Spack Configs
    <https://github.com/LLNL/radiuss-spack-configs>`_. Each job ultimately
    corresponds to one Spack spec.
  * The `RAJA/scripts/gitlab/build_and_test.py
    <https://github.com/LLNL/RAJA/tree/develop/scripts/gitlab/build_and_test.py>`_
    script contains RAJA-specific configuration, build, installation, and test
    steps. The ``JOB_CMD`` variable runs the shared ``rad-bat`` executable,
    which invokes this script after selecting or generating a host-config.

In the following sections, we discuss how these files are used in the 
steps of the RAJA GitLab CI testing process summarized above.

.. _gitlab_ci_pipelines-label:

Launching CI pipelines (step 2) 
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

In **step 2** of the diagram above, GitLab launches RAJA test pipelines
starting with the content of the ``RAJA/.gitlab-ci.yml`` file described above.
This file includes GitLab CI Components directly from the RADIUSS Shared CI
project using the syntax
``component: $CI_SERVER_FQDN/radiuss/radiuss-shared-ci/<component-name>@<version>``.
The available components include:

  * ``base-pipeline`` - Provides core templates for machine availability checks
    and pipeline orchestration
  * ``utility-draft-pr-filter`` - Filters out draft pull requests
  * Machine-specific pipeline components (``dane-pipeline``, ``matrix-pipeline``,
    ``corona-pipeline``, ``tioga-pipeline``, and ``tuolumne-pipeline``) - Define
    the build and test workflows for each machine

.. note:: **Component Versioning:** Components are versioned using the
   ``@<version>`` syntax (e.g., ``@v2025.12.0``). RAJA currently uses
   ``@v2025.12.0``. When updating to a new version of RADIUSS Shared CI
   components, all component references in ``.gitlab-ci.yml`` should be
   updated to use the same version to ensure consistency. Version numbers
   follow the ``v<YEAR>.<MONTH>.<PATCH>`` format.

Machine pipelines are defined inline in the ``.gitlab-ci.yml`` file using
trigger syntax with component includes. Each project creates and customizes
``.gitlab/custom-variables.yml`` locally (based on templates from RADIUSS
Shared CI) to define allocation settings for each machine, and
``.gitlab/custom-jobs.yml`` to define job-specific templates and behaviors.

Component Inputs
""""""""""""""""

Components accept inputs that configure their behavior. The main inputs used are:

**Base Pipeline Component:**
  * ``github_project_name`` - The GitHub project name (e.g., "RAJA")
  * ``github_project_org`` - The GitHub organization (e.g., "LLNL")
  * ``github_token`` - Token for GitHub API access (typically ``$GITHUB_TOKEN``)

**Draft PR Filter Component:**
  * ``github_token``, ``github_project_name``, ``github_project_org`` - Same as above
  * ``always_run_pattern`` - Regex pattern for branches that should always run
    (e.g., ``"^develop$|^main$|^v[0-9.]*-RC$"``)

**Machine Pipeline Components** (dane, matrix, corona, tioga, tuolumne):
  * ``job_cmd`` - The command to run for each job (for RAJA,
    ``"./scripts/radiuss-spack-configs/bin/rad-bat"``)
  * ``shared_alloc`` - Scheduler allocation for the shared allocation job
    (e.g., ``"--exclusive --time=120 --nodes=1"`` for SLURM)
  * ``job_alloc`` - Scheduler allocation for individual jobs within the shared allocation
    (e.g., ``"--nodes=1"`` for SLURM)
  * ``github_project_name``, ``github_project_org`` - For status reporting

Allocation settings are defined in ``.gitlab/custom-variables.yml`` and vary by
machine and scheduler type (SLURM for dane/matrix and Flux for
corona/tioga/tuolumne). For example::

  # Dane (SLURM) allocation settings
  DANE_SHARED_ALLOC: "--exclusive --reservation=ci --time=120 --nodes=1"
  DANE_JOB_ALLOC: "--reservation=ci --nodes=1"

Each job is defined in one of two places, depending on whether it is *shared*
with other projects or specific to RAJA. On the TOSS and Cray systems supported
by RADIUSS Spack Configs, a configuration refreshed through Spack has three
parts:

* a stack selecting the complete compiler, MPI, and optional accelerator
  toolkit;
* a spec selecting the remaining RAJA variants and dependency constraints; and
* a maintained host-config name.

The shared jobs are defined in files located in
``gitlab/radiuss-jobs/<MACHINE>.yml`` in the `RADIUSS Spack Configs Project
<https://github.com/LLNL/radiuss-spack-configs>`_.  Overrides (modifications)
of those jobs and other RAJA-specific jobs are defined in
``RAJA/.gitlab/jobs/<MACHINE>.yml`` files.

When rad-bat CI jobs provide a stack or spec, they spell the inputs
``RAD_BAT_STACK`` and ``RAD_BAT_SPEC``, including jobs shared by RSC. A job may
instead define only ``RAD_BAT_HOST_CONFIG_NAME`` when RAJA maintains that
host-config independently.

.. note::

   ``rad-bat`` also accepts the native RSC spellings
   ``RADIUSS_SPACK_STACK`` and ``RADIUSS_SPACK_SPEC`` so developers can retain
   the same values when switching between rad-bat and direct RSC use.

**Each shared job will be run as-is unless it is overridden** in the RAJA local
jobs file for the corresponding machine. For example, a shared job for the LC
dane machine may appear in the RADIUSS Spack Configs file 
``gitlab/radiuss-jobs/dane.yml`` as::

  gcc_13_3_1:
    variables:
      RAD_BAT_STACK: "gcc-13.3.1-mvapich2-2.3.7.gcc_13"
      RAD_BAT_SPEC: "${PROJECT_DANE_VARIANTS} ${PROJECT_DANE_DEPS}"
      RAD_BAT_HOST_CONFIG_NAME: "dane-gcc_13_3_1.cmake"
    extends: .job_on_dane

and then may be overridden in the ``RAJA/.gitlab/jobs/dane.yml``
file as::

  gcc_13_3_1:
    variables:
      DANE_JOB_ALLOC: "--time=60 --nodes=1"
    extends: .job_on_dane

In this example, the override changes only the resources appropriate for RAJA
testing. The shared stack, spec, and host-config name remain unchanged.

.. important:: A shared job override **must use the same job label as the
   shared job** defined in the RADIUSS Shared CI project.

RAJA-specific jobs whose configurations are not shared with other projects are
also defined in the ``RAJA/.gitlab/jobs/<MACHINE>.yml`` files.  For example::

  clang_14_0_6_gcc_11_2_1_desul_atomics:
    variables:
      RAD_BAT_STACK: "clang-14.0.6-gcc-11.2.1-mvapich2-2.3.7.clang_14"
      RAD_BAT_SPEC: "~shared +openmp +tests +desul ${PROJECT_DANE_DEPS}"
      RAD_BAT_HOST_CONFIG_NAME: "dane-clang_14_0_6_gcc_11_2_1_desul_atomics.cmake"
    extends: .job_on_dane

defines a RAJA job with desul atomics enabled on Dane. The compiler and MPI
implementation come from the stack rather than the project spec.

.. important:: Each stack used in GitLab CI must exist below the appropriate
   ``<system type>/stacks`` directory in the `RADIUSS Spack Configs
   <https://github.com/LLNL/radiuss-spack-configs>`_ project. Before enabling
   ordinary CI for a new maintained configuration, run an explicit
   ``RAD_BAT_MODE=spack`` refresh and commit the generated host-config.

.. _gitlab_ci_running-label:

Running a CI build and test pipeline  (steps 3, 4, 5, 6)
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

The shared ``rad-bat`` command and RAJA's
``scripts/gitlab/build_and_test.py`` adapter define the steps executed for each
build-and-test job. Both produce timed, collapsible sections in the job log.

The details of the various steps in the process may change from time to time.
However, the basic sequence is:

  #. Load the job's required modules before entering its scheduler step.
  #. In the ordinary ``host-config`` mode, select the maintained host-config
     named by the job without invoking Spack. In an explicitly requested
     ``spack`` refresh pipeline, use native Spack environments to concretize
     the job spec, install dependencies, and generate the host-config
     **(step 3)**.
  #. Run CMake to configure a build space passing the host-config file to it
     which contains all CMake variable settings for the configuration.
  #. Build RAJA and tests **(step 4)**.
  #. Run RAJA tests via ctest **(step 5)**.
  #. Export XML test reports for reporting in GitLab **(step 6)**, which is 
     done by the RADIUSS Shared CI Framework.
  #. Perform clean up tasks.

RAJA project-specific settings defining the Spack version and package
repositories are pinned in
`RAJA/.rad-bat.json <https://github.com/LLNL/RAJA/tree/develop/.rad-bat.json>`_.
The same file contains a conditional spec fragment mapping a non-empty
``CAMP_REFERENCE`` environment variable to
``^camp@git.{CAMP_REFERENCE}=main``. The caller supplies the reference: CI may
temporarily enable the commented example in ``.gitlab-ci.yml``, while a local
refresh may export the same variable in its shell. ``rad-bat`` evaluates the
mapping in both cases; the standalone RAJA build adapter does not. If the
variable is unset or empty, the fragment is omitted and Spack selects CAMP
normally. More dependencies can be supported with more entries in the
``spec_fragments`` array.

Conditional fragments only describe dependencies in the Spack spec. Source
checkout overrides used by multi-project testing belong to the project build
adapter instead; for example, RAJAPerf's ``RAJA_REFERENCE`` selects the
``tpl/RAJA`` checkout and is not a Spack dependency fragment.

Also, recall that to generate a host-config file, Spack uses packages and 
specs in the `RADIUSS Spack Configs project <https://github.com/LLNL/radiuss-spack-configs>`_ (a RAJA submodule), 
plus RAJA-specific specs defined in files in the `RAJA/.gitlab/jobs <https://github.com/LLNL/RAJA/tree/develop/.gitlab/jobs>`_ directory, as described earlier. Ordinary pipelines use the corresponding maintained files in ``RAJA/host-configs``. A missing maintained host-config is an error; refresh is never triggered implicitly.

To refresh the complete maintained set, manually start a pipeline with
``RAD_BAT_MODE=spack``. Each job publishes its generated host-config as an
artifact. Review and commit those files through the normal GitHub workflow;
the GitLab mirror is not modified by CI.

Generated host-configs contain readable provenance for the expanded spec and
stack, pinned repositories, RSC and Spack revisions, installation, and
originating CI job. RAJA currently sets ``RAD_BAT_PROVENANCE_POLICY=warn``:
host-config mode reports differences from the current declarative inputs but
continues the job. The ``error`` policy makes such differences blocking, while
``off`` disables the comparison. This check does not invoke Spack and cannot
detect moving references or changes in external installations.

.. _github_actions_ci-label:

==================
GitHub Actions CI
==================

We use GitHub Actions to run builds and tests for Linux, Windows, and MacOS 
environments. We use this tool to run Linux builds and tests for various 
less-common configurations, such as compiler versions that are not available 
on LC systems. While we do builds for CUDA, HIP, and SYCL RAJA GPU back-ends 
in the GitHub Actions Linux environment, RAJA tests are only run for CPU-only 
pipelines.

.. note:: GitHub Actions CI test jobs are run on every RAJA pull request, 
   regardless of whether it was made from a branch in the RAJA project repo 
   or from a fork of the repo.

GitHub Actions Testing Workflow
--------------------------------

The jobs run in the GitHub Actions testing workflow for RAJA are specified in
the `RAJA/.github/workflows/build.yml <https://github.com/LLNL/RAJA/blob/develop/.github/workflows/build.yml>`_ file. This file defines the job steps, commands,
compilers, etc. for each OS environment in the associated ``jobs:`` section.
A summary of the configurations we build are:

  * **Windows.** The ``build_windows:`` Windows section contains information
    for the Windows test builds. For example, we build and test RAJA as
    a static and shared library. This is indicated in the Windows ``strategy``
    section::

      strategy:
        matrix:
          shared:
          - args: 
            BUILD_SHARED_LIBS=On 
            CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS=On
        - args: BUILD_SHARED_LIBS=Off

    We use the Windows/compiler image provided by the GitHub Actions application
    indicated by::

      runs-on: windows-latest

    **MacOS.** The ``build_mac:`` section contains information for Mac test
    builds. We use the MacOS/compiler image provided by the GitHub Actions 
    application indicated by::

      runs-on: macos-latest

    **Linux.** The ``build_docker:`` section contains information for Linux
    test builds. We build and test RAJA using Docker container images
    maintained in the `RADIUSS Docker <https://github.com/LLNL/radiuss-docker>`_
    project on GitHub. The builds we do at any point in time are located in
    the ``strategy`` block, for example::

      strategy:
      matrix:
        target: [gcc12_debug, gcc13, clang13, clang15, rocm5.6, rocm5.6_desul, intel2024, intel2024_debug, intel2024_sycl]
     
    The Linux OS image used is indicated by::
   
      runs-on: ubuntu-latest 

Docker Builds
-------------

For each Linux/Docker pipeline, the base container images, CMake, build, and
test commands are located in `RAJA/Dockerfile <https://github.com/LLNL/RAJA/blob/develop/Dockerfile>`_.

The base container images are built and maintained in the 
`RADIUSS Docker <https://github.com/LLNL/radiuss-docker>`_ project.
These images are rebuilt regularly ensuring that we have the most up to date
builds of each container and compiler.

.. note:: Please see :ref:`docker_local-label` for more information about
          reproducing Docker builds locally for debugging purposes.
