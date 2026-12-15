Feature: LangChain learning path
  As a learner
  I want lessons from basics to production RAG
  So that each concept runs offline with fake models

  Scenario: Prompt lesson produces a greeting
    Given a fake chat model with a canned reply
    When I invoke the greeting chain
    Then I receive the canned reply

  Scenario: Production RAG passes its evaluation gate
    Given the bundled corpus and golden questions
    When I run the evaluation
    Then hit@3 and answer pass rates are 6 of 6
