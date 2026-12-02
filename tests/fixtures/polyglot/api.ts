import { User } from './models/user';
export * from './types';

export interface Repository<T> extends Base {
  find(id: string): Promise<T>;
}

export type UserId = string;

export enum Role {
  Admin,
  Member,
}

/** Service for users. */
export abstract class UserService extends BaseService implements Repository<User> {
  private cache = new Map<string, User>();

  async find(id: string): Promise<User> {
    return this.cache.get(id) ?? fetchUser(id);
  }

  protected abstract validate(user: User): boolean;
}

export namespace Util {
  export function slugify(text: string): string {
    return text.toLowerCase();
  }
}

export default function main(): void {
  new UserServiceImpl().find('1');
}
