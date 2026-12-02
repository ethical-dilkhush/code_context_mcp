import { reducer } from './reducer';
const utils = require('./utils');

/**
 * Creates a store holding state.
 */
export function createStore(initial) {
  let state = initial;
  return { get: () => state };
}

export const dispatch = async (store, action) => {
  const next = reducer(store.get(), action);
  utils.log(next);
  return next;
};

export class EventBus extends Emitter {
  constructor() {
    super();
    this.handlers = new Map();
  }

  // Register a handler.
  on(name, fn) {
    this.handlers.set(name, fn);
  }

  flush = () => {
    this.handlers.clear();
  };
}

Legacy.prototype.run = function (x) {
  return createStore(x);
};

module.exports.helper = function helper() {};

export default {
  name: 'thing',
  methods: {
    save() {
      return dispatch(this.store, { type: 'save' });
    },
    load: function () {
      const a = 1;
      return a;
    },
  },
};
